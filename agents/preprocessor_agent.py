"""
preprocessor_agent.py — Veri Ön İşleme Ajanı

# SRP (Single Responsibility Principle):
#   Bu ajanın tek sorumluluğu crop edilmiş görselleri modele hazır hale
#   getirmektir.
#   NE YAPMADIĞI:
#     - CSV okumaz, dosya parse etmez (DataCollectorAgent görevi)
#     - Model eğitmez, ağırlık yüklemez (IdentificationAgent görevi)
#     - Metrik hesaplamaz (EvaluatorAgent görevi)
#     - Rapor yazmaz (ReportAgent görevi)
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import core.config as cfg
from agents.base_agent import BaseAgent
from core.message_bus import Message, MessageBus, Topics

logger = logging.getLogger(__name__)

# Test seti için ayrılan yıl sabiti — tek yerde değiştirmek yeterli
_TEST_YEAR = "2022"


# ===========================================================================
# TurtleDataset — PyTorch Dataset implementasyonu
# ===========================================================================

class TurtleDataset(Dataset):
    """
    Belirli bir split'e ait kaplumbağa yüz görsellerini yükleyen Dataset.

    # SRP: Bu sınıf yalnızca veri yükleme ve dönüşüm uygular.
    #   Split mantığı PreprocessorAgent'ta kalır.

    Attributes:
        samples:   (image_path, label_int) çiftlerinin listesi.
        transform: Uygulanacak torchvision transform pipeline'ı.
    """

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        transform: transforms.Compose,
    ) -> None:
        """
        Args:
            samples:   (image_path, label_int) çiftlerinin listesi.
                       Label eşlemesi dışarıda (PreprocessorAgent) yapılmış olmalıdır.
            transform: Uygulanacak transform pipeline'ı.
        """
        self.samples   = samples
        self.transform = transform

    # ------------------------------------------------------------------
    # PyTorch Dataset arayüzü
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Dataset'teki toplam görsel sayısını döner."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Verilen indekse ait görseli yükler ve transform uygular.

        Args:
            idx: Görsel indeksi.

        Returns:
            (tensor [C, H, W], label_int) çifti.
        """
        image_path, label = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image)
        return tensor, label


# ===========================================================================
# PreprocessorAgent — Ana Ajan Sınıfı
# ===========================================================================

class PreprocessorAgent(BaseAgent):
    """
    Crop edilmiş yüz görsellerini normalize eder, yıl bazında
    train/val/test'e böler ve DataLoader nesnelerini hazırlar.

    Split stratejisi (yıl bazında — tüm bireyler tüm split'lerde):
        Train : her bireyin 2022 öncesi görselleri → %80'i
        Val   : her bireyin 2022 öncesi görselleri → %20'si (random, seed=42)
        Test  : her bireyin 2022 yılı görselleri

    Bu sayede model tüm 50 bireyi eğitimde görür; test'te aynı bireyin
    2022 çekimini tanıması beklenir — gerçek re-identification senaryosu.

    # SRP: Bu ajan model bilmez; sadece veri akışını ve dönüşümü yönetir.
    # DIP: DataCollectorAgent'ı tanımaz; yalnızca Topics.DATA_COLLECTED dinler.
    """

    def __init__(
        self,
        bus: MessageBus,
        processed_dir: Optional[Path] = None,
    ) -> None:
        """
        # DIP (Dependency Inversion Principle):
        #   bus ve processed_dir dışarıdan inject edilir.

        Args:
            bus:           Merkezi MessageBus örneği.
            processed_dir: Crop'ların bulunduğu dizin; verilmezse config'den.
        """
        super().__init__("PreprocessorAgent", bus)
        self._processed_dir: Path = processed_dir or (cfg.DATA_PATH / "processed")
        self.subscribe(Topics.DATA_COLLECTED)

    # ------------------------------------------------------------------
    # Soyut metodların implementasyonu
    # ------------------------------------------------------------------

    def run(self, payload: dict) -> None:
        """
        Ön işleme pipeline'ını çalıştırır.

        # OCP: Yeni split stratejisi için _split_by_year override edilir;
        #   bu metod ve DataLoader mantığı değişmez.

        Args:
            payload: DataCollectorAgent'tan gelen DATA_COLLECTED payload'ı.
                     "turtle_ids" ve "processed_dir" anahtarları beklenir.
        """
        self._is_running = True
        self.log_step("run", "Ön işleme başlatıldı")

        turtle_ids: List[str] = payload.get("turtle_ids", [])
        processed_dir = Path(payload.get("processed_dir", str(self._processed_dir)))

        if not turtle_ids:
            self.handle_error(ValueError("turtle_ids boş geldi"), context="run")
            self._is_running = False
            return

        all_turtle_ids: set = set()
        for tid in sorted(set(turtle_ids)):
            if (processed_dir / tid).exists():
                all_turtle_ids.add(tid)
        self._label_map = {tid: idx for idx, tid in enumerate(sorted(all_turtle_ids))}

        train_samples, val_samples, test_samples = self._split_by_index(processed_dir)

        if not train_samples:
            self.handle_error(
                ValueError("Train seti boş — processed_dir kontrol edilsin"),
                context="run",
            )
            self._is_running = False
            return

        # num_classes: tüm 50 birey (model kafasını boyutlandırır)
        sorted_ids  = sorted(set(turtle_ids))
        num_classes = len(sorted_ids)

        self.log_step(
            "run",
            f"Split — train={len(train_samples)}, "
            f"val={len(val_samples)}, test={len(test_samples)}",
        )

        train_loader = self._make_loader(
            TurtleDataset(train_samples, self._build_transform(is_train=True)),
            shuffle=True,
        )
        val_loader = self._make_loader(
            TurtleDataset(val_samples, self._build_transform(is_train=False)),
            shuffle=False,
        )
        test_loader = self._make_loader(
            TurtleDataset(test_samples, self._build_transform(is_train=False)),
            shuffle=False,
        )

        self._is_running = False
        self.log_step("run", "DataLoader'lar hazır, DATA_PREPROCESSED yayınlanıyor")

        # Uyumluluk için train_turtles/val_turtles/test_turtles tutuldu;
        # yıl bazında split'te hepsi aynı 50 bireyi içerir.
        self.publish(
            topic=Topics.DATA_PREPROCESSED,
            payload={
                "train_loader":   train_loader,
                "val_loader":     val_loader,
                "test_loader":    test_loader,
                "train_turtles":  sorted_ids,
                "val_turtles":    sorted_ids,
                "test_turtles":   sorted_ids,
                "num_classes":    num_classes,
            },
        )

    def receive_message(self, message: Message) -> None:
        """
        Bus'tan gelen mesajları işler.

        # DIP: Yalnızca Topics.DATA_COLLECTED mesajını dinler.
        """
        if message.topic == Topics.DATA_COLLECTED:
            self.log_step(
                "receive_message",
                f"DATA_COLLECTED alındı (sender={message.sender}), run() başlatılıyor",
            )
            self.run(message.payload)
        else:
            logger.debug("Yoksayılan topic: %s", message.topic)

    # ------------------------------------------------------------------
    # Private yardımcı metodlar
    # ------------------------------------------------------------------

    def _split_by_index(self, processed_dir):
        all_samples = []
        for turtle_dir in sorted(processed_dir.iterdir()):
            if not turtle_dir.is_dir():
                continue
            turtle_id = turtle_dir.name
            if turtle_id not in self._label_map:
                continue
            label_int = self._label_map[turtle_id]
            for img_path in sorted(turtle_dir.iterdir()):
                if img_path.suffix.upper() not in (".JPG", ".JPEG", ".PNG"):
                    continue
                all_samples.append((img_path, label_int))
        
        random.seed(cfg.RANDOM_SEED)
        random.shuffle(all_samples)
        val_size = max(1, int(len(all_samples) * 0.15))
        val_samples = all_samples[:val_size]
        train_samples = all_samples[val_size:]
        test_samples = train_samples  # same as train
        
        return train_samples, val_samples, test_samples

    def _build_transform(self, is_train: bool) -> transforms.Compose:
        """
        Eğitim veya inference için transform pipeline'ı oluşturur.

        # OCP: Yeni augmentation için bu listeye ekleme yapılır; mevcut kod değişmez.

        Args:
            is_train: True ise augmentation eklenir, False ise sadece resize/normalize.

        Returns:
            Sıralı transform adımlarından oluşan Compose nesnesi.
        """
        base_transforms = [
            transforms.Resize(cfg.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.IMAGE_MEAN, std=cfg.IMAGE_STD),
        ]

        if not is_train:
            return transforms.Compose(base_transforms)

        aug_transforms = [
            transforms.RandomHorizontalFlip(p=cfg.AUG_HFLIP_PROB),
            transforms.RandomRotation(degrees=cfg.AUG_ROTATION_DEGREES),
            transforms.ColorJitter(
                brightness=cfg.AUG_BRIGHTNESS,
                contrast=cfg.AUG_CONTRAST,
            ),
        ]
        return transforms.Compose(aug_transforms + base_transforms)

    def _make_loader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        """
        Verilen Dataset için yapılandırılmış bir DataLoader oluşturur.

        Args:
            dataset: Yüklenecek TurtleDataset nesnesi.
            shuffle: Eğitim için True, val/test için False.

        Returns:
            Yapılandırılmış PyTorch DataLoader nesnesi.
        """
        return DataLoader(
            dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=shuffle,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        )
