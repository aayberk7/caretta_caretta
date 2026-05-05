"""
identification_agent.py — Model Eğitim ve Embedding Üretim Ajanı

# SRP (Single Responsibility Principle):
#   Bu ajanın tek sorumluluğu modeli eğitmek ve embedding üretmektir.
#   NE YAPMADIĞI:
#     - Veri toplamaz, CSV okumaz (DataCollectorAgent görevi)
#     - Normalize etmez, DataLoader oluşturmaz (PreprocessorAgent görevi)
#     - Metrik hesaplamaz, confusion matrix üretmez (EvaluatorAgent görevi)
#     - Rapor yazmaz (ReportAgent görevi)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

import core.config as cfg
from agents.base_agent import BaseAgent
from core.message_bus import Message, MessageBus, Topics
from models.siamese_model import EmbeddingModel


class IdentificationAgent(BaseAgent):
    """
    EmbeddingModel'i CrossEntropyLoss ile eğitir; embedding çıkarımı yapar.

    Strateji: Classification-based embedding eğitimi.
    Az veriyle (300 görsel, 50 birey) Triplet Loss yetersiz kalır.
    CrossEntropyLoss ile her birey bir sınıf olarak öğrenilir;
    öğrenilen embedding uzayı değerlendirmede gallery-query eşleşmesi için kullanılır.

    # SRP: Eğitir ve embedding üretir. Metrik hesaplamaz, rapor yazmaz.
    # DIP: EvaluatorAgent bu ajanı doğrudan çağırmaz; MODEL_TRAINED mesajını dinler.
    """

    def __init__(
        self,
        bus: MessageBus,
        model: Optional[nn.Module] = None,
        criterion: Optional[nn.Module] = None,
    ) -> None:
        """
        # DIP (Dependency Inversion Principle):
        #   model ve criterion dışarıdan inject edilebilir — test ortamında
        #   mock model kullanmak ya da farklı loss denemek için bu sınıf
        #   değiştirilmez, sadece farklı argümanlar geçilir.

        Args:
            bus:       Merkezi MessageBus örneği.
            model:     Eğitilecek model; None ise DATA_PREPROCESSED payload'ından
                       num_classes alınarak EmbeddingModel oluşturulur.
            criterion: Loss fonksiyonu; None ise CrossEntropyLoss kullanılır.
        """
        super().__init__("IdentificationAgent", bus)

        # Cihaz tespiti — GPU varsa kullan, yoksa CPU
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.log_step("__init__", f"Cihaz: {self._device}")

        # model None ise DATA_PREPROCESSED'ta num_classes belli olunca oluşturulur
        self._model_override: Optional[nn.Module] = model
        self._criterion: nn.Module = criterion or nn.CrossEntropyLoss()

        self.subscribe(Topics.DATA_PREPROCESSED)

    # ------------------------------------------------------------------
    # Soyut metodların implementasyonu
    # ------------------------------------------------------------------

    def run(self, payload: dict) -> None:
        """
        Eğitim pipeline'ını çalıştırır.

        # OCP (Open/Closed Principle):
        #   Farklı bir model denemek için sadece EmbeddingModel değişir
        #   ya da constructor'a inject edilir; bu metod dokunulmaz.

        Args:
            payload: PreprocessorAgent'tan gelen DATA_PREPROCESSED payload'ı.
                     "train_loader", "val_loader", "num_classes" beklenir.
        """
        self._is_running = True
        self.log_step("run", "Eğitim başlatıldı")

        best_path = cfg.CHECKPOINTS_PATH / "best_model.pth"
        if best_path.exists():
            num_classes = payload.get("num_classes", cfg.NUM_TURTLES)
            self._model = EmbeddingModel(num_classes=num_classes).to(self._device)
            self._model.load(best_path)
            self.log_step("run", "Existing checkpoint loaded — skipping training")
            self._is_running = False
            self.publish(
                topic=Topics.MODEL_TRAINED,
                payload={
                    "model":         self._model,
                    "train_history": [],
                    "best_epoch":    0,
                    "device":        str(self._device),
                    "extract_fn":    self._extract_embeddings,
                },
            )
            return

        train_loader: DataLoader = payload["train_loader"]
        val_loader: DataLoader   = payload["val_loader"]

        num_classes: int = payload.get("num_classes", cfg.NUM_TURTLES)

        if self._model_override is not None:
            self._model = self._model_override.to(self._device)
        else:
            self._model = EmbeddingModel(num_classes=num_classes).to(self._device)

        trainable_params = filter(lambda p: p.requires_grad, self._model.parameters())
        self._optimizer = Adam(
            trainable_params,
            lr=cfg.LEARNING_RATE,
            weight_decay=cfg.WEIGHT_DECAY,
        )
        self._scheduler = StepLR(
            self._optimizer,
            step_size=cfg.LR_STEP_SIZE,
            gamma=cfg.LR_GAMMA,
        )

        train_history, best_epoch = self._train_loop(train_loader, val_loader)

        best_path = cfg.CHECKPOINTS_PATH / "best_model.pth"
        self._model.save(best_path)
        self.log_step("run", f"En iyi model kaydedildi: {best_path}")

        self._is_running = False
        self.publish(
            topic=Topics.MODEL_TRAINED,
            payload={
                "model":         self._model,
                "train_history": train_history,
                "best_epoch":    best_epoch,
                "device":        str(self._device),
                "extract_fn":    self._extract_embeddings,
            },
        )

    def receive_message(self, message: Message) -> None:
        """
        Bus'tan gelen mesajları işler.

        Topics.DATA_PREPROCESSED → run() tetiklenir.
        Diğer topic'ler yoksayılır.
        """
        if message.topic == Topics.DATA_PREPROCESSED:
            self.log_step(
                "receive_message",
                f"DATA_PREPROCESSED alındı (sender={message.sender})",
            )
            self.run(message.payload)
        else:
            import logging
            logging.getLogger(self.name).debug("Yoksayılan topic: %s", message.topic)

    # ------------------------------------------------------------------
    # Private eğitim metodları
    # ------------------------------------------------------------------

    def _train_loop(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Tuple[List[Dict], int]:
        """
        EPOCHS kadar eğitim döngüsü çalıştırır; early stopping uygular.

        Args:
            train_loader: PreprocessorAgent'ın standart train loader'ı.
            val_loader:   PreprocessorAgent'ın standart val loader'ı.

        Returns:
            (train_history, best_epoch)
            train_history: her epoch için {epoch, train_loss, val_loss} dict'i
            best_epoch: en iyi val_loss'un gerçekleştiği epoch numarası
        """
        train_history: List[Dict] = []
        best_val_loss = math.inf
        best_epoch    = 0
        patience_ctr  = 0

        for epoch in range(1, cfg.EPOCHS + 1):
            train_loss = self._train_one_epoch(train_loader)
            val_loss   = self._validate(val_loader)
            self._scheduler.step()

            record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
            train_history.append(record)

            self.log_step(
                "_train_loop",
                f"Epoch {epoch}/{cfg.EPOCHS} — "
                f"train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}",
            )

            # En iyi modeli kaydet
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch    = epoch
                patience_ctr  = 0
                self._save_checkpoint(epoch, val_loss)
            else:
                patience_ctr += 1
                if patience_ctr >= cfg.EARLY_STOPPING_PATIENCE:
                    self.log_step(
                        "_train_loop",
                        f"Early stopping tetiklendi (patience={cfg.EARLY_STOPPING_PATIENCE})",
                    )
                    break

        return train_history, best_epoch

    def _train_one_epoch(self, loader: DataLoader) -> float:
        """
        Bir epoch boyunca modeli CrossEntropyLoss ile eğitir.

        Args:
            loader: (images, labels) çiftleri döndüren DataLoader.

        Returns:
            Epoch boyunca hesaplanan ortalama CrossEntropy loss.
        """
        self._model.train()
        total_loss = 0.0

        for images, labels in loader:
            images = images.to(self._device)
            labels = labels.to(self._device)

            self._optimizer.zero_grad()

            # forward_train → sınıflandırma logiti üretir
            logits = self._model.forward_train(images)  # [B, num_classes]
            loss   = self._criterion(logits, labels)
            loss.backward()
            self._optimizer.step()

            total_loss += loss.item()

        return total_loss / max(len(loader), 1)

    def _validate(self, loader: DataLoader) -> float:
        """
        Validation seti üzerinde CrossEntropyLoss hesaplar.

        Args:
            loader: (images, labels) çiftleri döndüren val DataLoader.

        Returns:
            Ortalama validation loss.
        """
        self._model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self._device)
                labels = labels.to(self._device)

                logits = self._model.forward_train(images)  # [B, num_classes]
                loss   = self._criterion(logits, labels)
                total_loss += loss.item()

        return total_loss / max(len(loader), 1)

    def _extract_embeddings(
        self, loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Tüm loader'ı gezerek L2-normalize embedding vektörleri ve label'larını toplar.

        EvaluatorAgent bu metodu MODEL_TRAINED payload'ındaki
        "extract_fn" anahtarı üzerinden çağırır.

        Args:
            loader: Standart (images, labels) DataLoader.

        Returns:
            embeddings: shape (N, EMBEDDING_DIM) numpy array
            labels:     shape (N,) numpy array, integer label'lar
        """
        self._model.eval()
        all_embeddings: List[np.ndarray] = []
        all_labels:     List[int]        = []

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self._device)
                emb = self._model(images)  # [B, EMBEDDING_DIM], L2-normalized
                all_embeddings.append(emb.cpu().numpy())
                all_labels.extend(labels.numpy().tolist())

        embeddings = np.vstack(all_embeddings)  # (N, EMBEDDING_DIM)
        labels_arr = np.array(all_labels)        # (N,)
        return embeddings, labels_arr

    # ------------------------------------------------------------------
    # Yardımcı metodlar
    # ------------------------------------------------------------------

    def _save_checkpoint(self, epoch: int, val_loss: float) -> None:
        """
        Ara checkpoint'i checkpoints/ dizinine kaydeder.

        Args:
            epoch:    Mevcut epoch numarası.
            val_loss: Bu epoch'un validation loss'u.
        """
        cfg.CHECKPOINTS_PATH.mkdir(parents=True, exist_ok=True)
        ckpt_path = cfg.CHECKPOINTS_PATH / f"ckpt_epoch{epoch:03d}_val{val_loss:.4f}.pth"
        self._model.save(ckpt_path)
        self.log_step("_save_checkpoint", f"Checkpoint: {ckpt_path.name}")
