"""
evaluator_agent.py — Model Değerlendirme Ajanı

# SRP (Single Responsibility Principle):
#   Bu ajanın tek sorumluluğu eğitilmiş modelin test performansını ölçmektir.
#   NE YAPMADIĞI:
#     - Model eğitmez, ağırlık güncellemez (IdentificationAgent görevi)
#     - Veri okumaz, crop etmez (DataCollectorAgent görevi)
#     - Normalize etmez, DataLoader oluşturmaz (PreprocessorAgent görevi)
#     - Rapor yazmaz, dosyaya kaydetmez (ReportAgent görevi)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

import core.config as cfg
from agents.base_agent import BaseAgent
from core.message_bus import Message, MessageBus, Topics


class EvaluatorAgent(BaseAgent):
    """
    Eğitilmiş modelin test setindeki re-identification performansını ölçer.

    Değerlendirme stratejisi — Train-Gallery / Test-Query:
        - Train embedding'leri → gallery (referans uzayı)
        - Test embedding'leri  → query   (2022 görselleri)

        Her test embedding'i (2022 çekimi) için tüm train gallery'sine
        L2 mesafesi hesaplanır; en yakın embedding'in label'ı tahmin olur.

        Bu yaklaşım gerçek re-identification senaryosunu simüle eder:
        "Bu kaplumbağayı daha önce görmüştüm, kim olduğunu hatırlıyor muyum?"
        Model tüm 50 bireyi eğitimde gördüğünden meaningful embedding üretir.

    # SRP: Sadece ölçer. Model eğitmez, veri okumaz, rapor yazmaz.
    # DIP: IdentificationAgent'ı doğrudan tanımaz; MODEL_TRAINED mesajını dinler.
    """

    def __init__(
        self,
        bus: MessageBus,
        test_loader: DataLoader,
        train_loader: DataLoader,
    ) -> None:
        """
        # DIP (Dependency Inversion Principle):
        #   test_loader ve train_loader dışarıdan inject edilir.

        Args:
            bus:          Merkezi MessageBus örneği.
            test_loader:  PreprocessorAgent'ın ürettiği test DataLoader'ı.
            train_loader: PreprocessorAgent'ın ürettiği train DataLoader'ı.
                          Gallery (referans embedding uzayı) olarak kullanılır.
        """
        super().__init__("EvaluatorAgent", bus)

        self._test_loader: DataLoader  = test_loader
        self._train_loader: DataLoader = train_loader

        self.subscribe(Topics.MODEL_TRAINED)

    # ------------------------------------------------------------------
    # Soyut metodların implementasyonu
    # ------------------------------------------------------------------

    def run(self, payload: dict) -> None:
        """
        Değerlendirme pipeline'ını çalıştırır.

        Akış:
            1. Train embedding'lerini çıkar → gallery
            2. Test embedding'lerini çıkar  → query (2022 görselleri)
            3. Her query için en yakın gallery embedding'i bul → tahmin
            4. Metrikleri hesapla ve EVALUATION_DONE yayınla

        Args:
            payload: IdentificationAgent'tan gelen MODEL_TRAINED payload'ı.
                     "extract_fn", "train_history" anahtarları beklenir.
        """
        self._is_running = True
        self.log_step("run", "Değerlendirme başlatıldı")

        extract_fn: Callable      = payload["extract_fn"]
        train_history: List[Dict] = payload.get("train_history", [])

        # Gallery: train embedding'leri — model bunları eğitimde gördü
        self.log_step("run", "Train (gallery) embedding'leri çıkarılıyor")
        train_embs, train_labels = extract_fn(self._train_loader)

        # Query: test embedding'leri — 2022 görselleri
        self.log_step("run", "Test (query) embedding'leri çıkarılıyor")
        test_embs, test_labels = extract_fn(self._test_loader)

        # Label hizalaması doğrulama — BUG FIX sonrası train/test label'ları uyuşmalı
        self.log_step("DEBUG", f"Train labels sample: {sorted(set(train_labels.tolist()))[:5]}")
        self.log_step("DEBUG", f"Test labels sample:  {sorted(set(test_labels.tolist()))[:5]}")

        # Her test embedding'i için gallery'den en yakın eşleşmeyi bul
        self.log_step("run", "Gallery-query eşleşmesi yapılıyor")
        predictions = self._predict_gallery_match(
            train_embs, train_labels, test_embs
        )

        # Metrikleri hesapla ve logla
        metrics = self._compute_metrics(test_labels, predictions)

        self._is_running = False
        self.publish(
            topic=Topics.EVALUATION_DONE,
            payload={
                "accuracy":           metrics["accuracy"],
                "precision":          metrics["precision"],
                "recall":             metrics["recall"],
                "f1":                 metrics["f1"],
                "confusion_matrix":   metrics["confusion_matrix"],
                "predictions":        predictions,
                "true_labels":        test_labels,
                "threshold_accuracy": metrics["accuracy"],  # uyumluluk için
                "train_history":      train_history,
            },
        )

    def receive_message(self, message: Message) -> None:
        """
        Bus'tan gelen mesajları işler.

        # DIP: Bu ajan IdentificationAgent'ı doğrudan çağırmaz.
        #   Topics.MODEL_TRAINED mesajını dinler.
        """
        if message.topic == Topics.MODEL_TRAINED:
            self.log_step(
                "receive_message",
                f"MODEL_TRAINED alındı (sender={message.sender}), run() başlatılıyor",
            )
            self.run(message.payload)
        else:
            import logging
            logging.getLogger(self.name).debug("Yoksayılan topic: %s", message.topic)

    # ------------------------------------------------------------------
    # Private metodlar
    # ------------------------------------------------------------------

    def _predict_gallery_match(
        self,
        train_embs: np.ndarray,
        train_labels: np.ndarray,
        test_embs: np.ndarray,
    ) -> np.ndarray:
        """
        Her test embedding için train gallery'sindeki en yakın eşleşmeyi bulur.

        Strateji: Tüm train embedding'lerini gallery olarak kullan.
        Her bireyden birden fazla referans bulunduğundan eşleştirme daha güvenilir.
        L2 mesafesi (Euclidean): L2-normalize embedding'lerde cosine benzerliğiyle
        monoton ilişkilidir — en küçük mesafe = en yüksek benzerlik.

        # SRP: Eşleştirme mantığı bu metotta izole edildi.
        #   Gallery kaynağı değişirse sadece run() güncellenir, bu metod değişmez.

        Args:
            train_embs:   Train embedding'leri, shape (N_train, EMBEDDING_DIM).
            train_labels: Train label'ları, shape (N_train,).
            test_embs:    Test embedding'leri, shape (N_test, EMBEDDING_DIM).

        Returns:
            Tahmin edilen label'lar, shape (N_test,).
        """
        predictions: List[int] = []

        for query_emb in test_embs:
            # query_emb: (EMBEDDING_DIM,)
            diff      = train_embs - query_emb        # (N_train, EMBEDDING_DIM)
            distances = np.linalg.norm(diff, axis=1)  # (N_train,)
            best_idx  = int(np.argmin(distances))
            predictions.append(int(train_labels[best_idx]))

        return np.array(predictions)

    def _compute_metrics(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
    ) -> Dict:
        """
        Sınıflandırma metriklerini hesaplar ve loglar.

        Args:
            true_labels: Gerçek label dizisi, shape (N,).
            pred_labels: Tahmin edilen label dizisi, shape (N,).

        Returns:
            {"accuracy", "precision", "recall", "f1", "confusion_matrix"} dict'i.
        """
        acc  = accuracy_score(true_labels, pred_labels)
        prec = precision_score(
            true_labels, pred_labels, average="macro", zero_division=0
        )
        rec  = recall_score(
            true_labels, pred_labels, average="macro", zero_division=0
        )
        f1   = f1_score(
            true_labels, pred_labels, average="macro", zero_division=0
        )
        cm   = confusion_matrix(true_labels, pred_labels)

        self.log_step(
            "_compute_metrics",
            f"Accuracy: {acc:.2%} | Precision: {prec:.4f} | "
            f"Recall: {rec:.4f} | F1: {f1:.4f}",
        )

        hedef_bilgisi = "✓ Hedef aşıldı" if acc >= 0.60 else "✗ Hedef altında"
        self.log_step("_compute_metrics", f"Re-ID hedefi (%60+): {hedef_bilgisi}")

        return {
            "accuracy":         acc,
            "precision":        prec,
            "recall":           rec,
            "f1":               f1,
            "confusion_matrix": cm,
        }
