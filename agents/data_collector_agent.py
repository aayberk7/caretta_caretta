"""
data_collector_agent.py — Veri Toplama Ajanı

# SRP (Single Responsibility Principle):
#   Bu ajanın tek sorumluluğu ham veriyi toplamak ve crop etmektir.
#   NE YAPMADIĞI:
#     - Modeli bilmez, ağırlık yüklemez
#     - Normalize etmez, tensor'a çevirmez (PreprocessorAgent görevi)
#     - Metrik hesaplamaz (EvaluatorAgent görevi)
#     - Rapor yazmaz (ReportAgent görevi)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from PIL import Image, UnidentifiedImageError

import core.config as cfg
from agents.base_agent import BaseAgent
from core.message_bus import Message, MessageBus, Topics

logger = logging.getLogger(__name__)


class DataCollectorAgent(BaseAgent):
    """
    annotations.csv'yi okur, dosya adlarını parse eder, bounding box ile
    yüz bölgesini crop edip data/processed/ altına kaydeder.

    # SRP: Bu sınıf yalnızca ham veri hazırlama ile ilgilenir.
    #   Normalizasyon, model ve raporlama tamamen dışındadır.

    # OCP: Yeni bir veri kaynağı (örn. farklı CSV formatı) eklemek için
    #   bu sınıfı değiştirmek gerekmez; BaseAgent'ı genişleten yeni bir
    #   ajan yazılır.
    """

    def __init__(
        self,
        bus: MessageBus,
        annotations_csv: Optional[Path] = None,
        images_dir: Optional[Path] = None,
    ) -> None:
        """
        # DIP (Dependency Inversion Principle):
        #   bus, annotations_csv ve images_dir dışarıdan inject edilir.
        #   Bu sınıf kendi MessageBus'ını veya dosya yollarını yaratmaz;
        #   test ortamında farklı değerlerle kolayca değiştirilebilir.

        Args:
            bus:             Merkezi MessageBus örneği.
            annotations_csv: CSV dosyası yolu; verilmezse config'den alınır.
            images_dir:      Ham görsel dizini; verilmezse config'den alınır.
        """
        super().__init__("DataCollectorAgent", bus)

        # Config default'ları — dışarıdan inject edilmezse kullanılır
        self._annotations_csv: Path = annotations_csv or cfg.RAW_ANNOTATIONS_CSV
        self._images_dir: Path = images_dir or cfg.RAW_IMAGES_PATH
        self._processed_dir: Path = cfg.DATA_PATH / "processed"

        # Pipeline başlayınca otomatik tetiklensin
        self.subscribe(Topics.PIPELINE_STARTED)

    # ------------------------------------------------------------------
    # Soyut metodların implementasyonu
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Ana iş akışını sırayla çalıştırır.

        # OCP: Yeni bir veri kaynağı eklemek bu metodu değiştirmez;
        #   BaseAgent genişletilerek yeni bir ajan yazılır.
        """
        self._is_running = True
        self.log_step("run", "Veri toplama başlatıldı")

        annotations = self._load_annotations()
        if annotations is None:
            self._is_running = False
            return

        total, failed, turtle_ids = self._process_all_rows(annotations)

        self._is_running = False
        self.log_step("run", f"Tamamlandı — toplam={total}, başarısız={failed}")

        # Sonucu pipeline'daki sonraki ajana ilet
        self.publish(
            topic=Topics.DATA_COLLECTED,
            payload={
                "total_images": total,
                "failed_images": failed,
                "turtle_ids": sorted(turtle_ids),
                "processed_dir": str(self._processed_dir),
            },
        )

    def receive_message(self, message: Message) -> None:
        """
        Bus'tan gelen mesajları işler.

        Topics.PIPELINE_STARTED → run() tetiklenir.
        Diğer topic'ler yoksayılır.
        """
        if message.topic == Topics.PIPELINE_STARTED:
            self.log_step("receive_message", "PIPELINE_STARTED alındı, run() başlatılıyor")
            self.run()
        else:
            # Bu ajan yalnızca kendi topic'ini dinler
            logger.debug("Yoksayılan topic: %s", message.topic)

    # ------------------------------------------------------------------
    # Private yardımcı metodlar — her biri tek iş yapar
    # ------------------------------------------------------------------

    def _load_annotations(self) -> Optional[pd.DataFrame]:
        """
        CSV dosyasını okur ve zorunlu sütunların varlığını doğrular.

        Returns:
            Geçerli DataFrame; CSV yoksa veya sütun eksikse None.
        """
        if not self._annotations_csv.exists():
            self.handle_error(
                FileNotFoundError(self._annotations_csv),
                context="_load_annotations",
            )
            return None

        df = pd.read_csv(self._annotations_csv)

        required_columns = {
            "label_name", "bbox_x", "bbox_y",
            "bbox_width", "bbox_height", "image_name",
        }
        missing = required_columns - set(df.columns)
        if missing:
            self.handle_error(
                ValueError(f"Eksik sütunlar: {missing}"),
                context="_load_annotations",
            )
            return None

        # Sadece "Head" etiketli satırları al (config sabiti)
        df = df[df["label_name"] == cfg.ANNOTATION_LABEL].reset_index(drop=True)
        self.log_step("_load_annotations", f"{len(df)} Head kaydı yüklendi")
        return df

    def _parse_filename(self, image_name: str) -> Optional[Dict[str, str]]:
        """
        Dosya adını parse ederek turtle_id, year ve angle bilgilerini çıkarır.

        Dosya adı formatı: {turtle_id}_{year}_{angle}_{rest}.JPG
        İndisler config.py'dan alınır — magic number kullanılmaz.

        Args:
            image_name: Örn. "01_2017_left_DSC03532.JPG"

        Returns:
            {"turtle_id": "01", "year": "2017", "angle": "left"} veya None.
        """
        parts = image_name.split(cfg.FILENAME_SEP)

        min_parts_needed = max(cfg.TURTLE_ID_INDEX, cfg.YEAR_INDEX, cfg.ANGLE_INDEX) + 1
        if len(parts) < min_parts_needed:
            logger.warning("Parse edilemiyor (yetersiz parça): %s", image_name)
            return None

        turtle_id = parts[cfg.TURTLE_ID_INDEX]
        year      = parts[cfg.YEAR_INDEX]
        angle     = parts[cfg.ANGLE_INDEX]

        if angle not in cfg.ANGLES:
            logger.warning("Geçersiz açı '%s': %s", angle, image_name)
            return None

        return {"turtle_id": turtle_id, "year": year, "angle": angle}

    def _crop_head(self, image_path: Path, bbox: Dict[str, int]) -> Optional[Image.Image]:
        """
        Verilen bounding box koordinatlarıyla yüz bölgesini crop eder.

        PIL crop formatı (left, upper, right, lower):
            left  = bbox_x
            upper = bbox_y
            right = bbox_x + bbox_width
            lower = bbox_y + bbox_height

        Args:
            image_path: Açılacak görsel dosyasının tam yolu.
            bbox:       {"x", "y", "w", "h"} integer'ları içeren dict.

        Returns:
            Crop edilmiş PIL Image nesnesi; hata durumunda None.
        """
        if not image_path.exists():
            logger.warning("Görsel bulunamadı: %s", image_path)
            return None

        try:
            image = Image.open(image_path).convert("RGB")
        except UnidentifiedImageError as exc:
            logger.warning("Görsel açılamadı: %s — %s", image_path, exc)
            return None

        x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
        if w <= 0 or h <= 0:
            logger.warning("Geçersiz bbox boyutu (w=%d, h=%d): %s", w, h, image_path)
            return None

        # PIL crop için (left, upper, right, lower) koordinatları
        crop_box = (x, y, x + w, y + h)
        crop = image.crop(crop_box)
        return crop

    def _save_crop(
        self, crop: Image.Image, turtle_id: str, image_name: str
    ) -> Optional[Path]:
        """
        Crop edilmiş görseli data/processed/{turtle_id}/{image_name} olarak kaydeder.

        Hedef dizin yoksa otomatik oluşturulur.

        Args:
            crop:       Kaydedilecek PIL Image nesnesi.
            turtle_id:  Bireysel kaplumbağa kimliği (klasör adı).
            image_name: Orijinal dosya adı (crop dosya adı olarak kullanılır).

        Returns:
            Kaydedilen dosyanın Path'i; başarısız olursa None.
        """
        target_dir = self._processed_dir / turtle_id
        target_dir.mkdir(parents=True, exist_ok=True)

        target_path = target_dir / image_name
        try:
            crop.save(target_path)
            return target_path
        except OSError as exc:
            logger.error("Kayıt başarısız: %s — %s", target_path, exc)
            return None

    # ------------------------------------------------------------------
    # İç koordinasyon — satır bazlı döngü yönetimi
    # ------------------------------------------------------------------

    def _process_all_rows(
        self, df: pd.DataFrame
    ) -> tuple[int, int, List[str]]:
        """
        DataFrame'deki her satır için parse → crop → save akışını çalıştırır.

        Args:
            df: _load_annotations()'dan gelen DataFrame.

        Returns:
            (toplam_işlenen, başarısız, benzersiz_turtle_id_listesi)
        """
        total = 0
        failed = 0
        turtle_ids: List[str] = []

        for _, row in df.iterrows():
            total += 1
            image_name: str = row["image_name"]

            parsed = self._parse_filename(image_name)
            if parsed is None:
                failed += 1
                continue

            image_path = self._images_dir / image_name
            bbox = {
                "x": int(row["bbox_x"]),
                "y": int(row["bbox_y"]),
                "w": int(row["bbox_width"]),
                "h": int(row["bbox_height"]),
            }

            crop = self._crop_head(image_path, bbox)
            if crop is None:
                failed += 1
                continue

            saved_path = self._save_crop(crop, parsed["turtle_id"], image_name)
            if saved_path is None:
                failed += 1
                continue

            turtle_ids.append(parsed["turtle_id"])
            logger.debug("Crop kaydedildi: %s", saved_path)

        # Tekrar eden ID'leri kaldır
        unique_turtle_ids = list(dict.fromkeys(turtle_ids))
        return total, failed, unique_turtle_ids
