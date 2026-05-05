"""
web/services.py — Re-Identification Servis Katmanı

Bu modül, model yükleme, galeri oluşturma ve cosine-similarity tabanlı
eşleştirme mantığını kapsüller.

# SRP  : Bu sınıf yalnızca çıkarım (inference) ve eşleştirme iş mantığından
#         sorumludur. HTTP katmanı (app.py) buradaki detayları bilmez.
# DIP  : app.py bu somut sınıfa değil, sağladığı arayüze (predict, load_gallery)
#         bağımlıdır; ileride farklı bir model/service ile değiştirilebilir.
# OCP  : Yeni eşleştirme stratejisi (örn. k-NN yerine ANN) eklenecekse
#         predict() metodunun imzası değiştirilmeden alt sınıf oluşturulabilir.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import core.config as cfg
from models.siamese_model import EmbeddingModel


class ReIdentificationService:
    """
    Kaplumbağa re-identification iş mantığını kapsülleyen servis sınıfı.

    Sorumlulukları:
        - EmbeddingModel'i diskten yüklemek
        - Galeri embedding'lerini hazırlamak
        - Sorgu görseli için en yakın eşleşmeyi döndürmek

    # SRP: Yalnızca inference ve eşleştirme mantığından sorumludur.
    #      HTTP yönlendirme, JSON serileştirme vb. bu sınıfın konusu değildir.
    """

    # ------------------------------------------------------------------ #
    # Kurucu                                                               #
    # ------------------------------------------------------------------ #

    def __init__(self) -> None:
        self._model: EmbeddingModel | None = None
        self._gallery: Dict[str, np.ndarray] = {}
        self._transform: transforms.Compose = self._build_transform()

    # ------------------------------------------------------------------ #
    # Genel (public) API                                                   #
    # ------------------------------------------------------------------ #

    def load(self, checkpoint_path: Path) -> None:
        """
        Modeli diskten yükler ve eval moduna alır.

        # SRP: Yükleme sorumluluğu burada izole edilir; app.py yalnızca
        #      bu metodu çağırır, Path bilgisine ihtiyaç duymaz.
        """
        self._model = EmbeddingModel(num_classes=cfg.NUM_TURTLES)
        self._model.load(checkpoint_path)
        self._model.eval()

    def build_gallery(self, processed_dir: Path) -> None:
        """
        İşlenmiş görüntü dizininden galeri embedding'lerini oluşturur.

        Her bireyin tüm görüntülerinden ortalama embedding alınır.
        Bu yaklaşım, tek bir görüntüye göre daha dayanıklı (robust) bir
        referans profil oluşturur.

        # SRP: Galeri oluşturma mantığı burada izole edilir.
        #      app.py sadece bu metodu çağırır; disk I/O detayını bilmez.
        """
        if self._model is None:
            raise RuntimeError("load() çağrılmadan build_gallery() çağrılamaz.")

        gallery: Dict[str, np.ndarray] = {}
        for turtle_dir in sorted(processed_dir.iterdir()):
            if not turtle_dir.is_dir():
                continue
            turtle_id = turtle_dir.name
            embeddings: List[np.ndarray] = []
            for img_path in sorted(turtle_dir.iterdir()):
                if img_path.suffix.upper() not in (".JPG", ".JPEG", ".PNG"):
                    continue
                emb = self._embed_image_from_path(img_path)
                embeddings.append(emb)
            if embeddings:
                gallery[turtle_id] = np.mean(embeddings, axis=0)

        self._gallery = gallery

    def predict(self, image_bytes: bytes, top_k: int = 3) -> List[Dict]:
        """
        Ham görüntü byte'larından top-k en yakın eşleşmeyi döndürür.

        Args:
            image_bytes: Yüklenen görüntünün ham byte içeriği.
            top_k:       Kaç sonuç döndürüleceği.

        Returns:
            [{"rank": int, "turtle_id": str, "similarity": float}, ...]
        """
        if self._model is None:
            raise RuntimeError("Servis henüz yüklenmedi. load() çağırın.")

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        query_emb = self._embed_image(img)

        scores = self._compute_scores(query_emb)
        top_k_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [
            {
                "rank": rank,
                "turtle_id": turtle_id,
                "similarity": round((score + 1) / 2 * 100, 1),
            }
            for rank, (turtle_id, score) in enumerate(top_k_results, 1)
        ]

    @property
    def gallery_size(self) -> int:
        """Galerideki birey sayısını döndürür."""
        return len(self._gallery)

    # ------------------------------------------------------------------ #
    # Özel (private) yardımcı metodlar                                    #
    # ------------------------------------------------------------------ #

    def _build_transform(self) -> transforms.Compose:
        """
        Görüntü ön-işleme dönüşüm zincirini oluşturur.

        # SRP: Transform konfigürasyonu burada izole edilir; config değişirse
        #      yalnızca bu metod güncellenir.
        """
        return transforms.Compose([
            transforms.Resize(cfg.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(cfg.IMAGE_MEAN, cfg.IMAGE_STD),
        ])

    def _embed_image(self, img: Image.Image) -> np.ndarray:
        """PIL Image'ı L2-normalize edilmiş embedding'e dönüştürür."""
        tensor = self._transform(img).unsqueeze(0)
        with torch.no_grad():
            return self._model(tensor).squeeze().numpy()

    def _embed_image_from_path(self, path: Path) -> np.ndarray:
        """Disk yolundan görüntü okuyup embedding üretir."""
        img = Image.open(path).convert("RGB")
        return self._embed_image(img)

    def _compute_scores(self, query_emb: np.ndarray) -> Dict[str, float]:
        """
        Sorgu embedding'i ile galeri arasındaki cosine similarity skorlarını hesaplar.

        # SRP: Matematiksel hesaplama mantığı predict() içine gömülü değil,
        #      ayrı bir private metotta izole edilir.
        """
        scores: Dict[str, float] = {}
        for turtle_id, gallery_emb in self._gallery.items():
            norm_q = np.linalg.norm(query_emb)
            norm_g = np.linalg.norm(gallery_emb)
            sim = float(np.dot(query_emb, gallery_emb) / (norm_q * norm_g + 1e-8))
            scores[turtle_id] = sim
        return scores
