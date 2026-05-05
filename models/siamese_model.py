"""
siamese_model.py — EfficientNet-B0 Tabanlı Embedding + Classification Modeli

Bu dosyada tek sınıf bulunur:
    EmbeddingModel  — EfficientNet-B0 backbone + embedding head + classification head

Strateji: CrossEntropyLoss ile sınıflandırma eğitimi yapılır; bu sayede
az veriyle (300 görsel) güçlü embedding uzayı öğrenilir.
Değerlendirmede ise classification head kullanılmaz; L2-normalize embedding
vektörleriyle gallery-query eşleşmesi yapılır.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

import core.config as cfg
from models.base_model import BaseModel


# ===========================================================================
# EmbeddingModel
# ===========================================================================

class EmbeddingModel(BaseModel):
    """
    EfficientNet-B0 backbone üzerine inşa edilmiş embedding + classification ağı.

    Giriş            : [B, 3, 224, 224] tensör
    forward() çıkışı : [B, EMBEDDING_DIM] L2-normalize edilmiş embedding vektörü
    forward_train()  : [B, num_classes]   ham logit (CrossEntropyLoss için)

    # OCP (Open/Closed Principle):
    #   Farklı bir backbone denemek için yalnızca bu sınıfı değiştirmek yeterli;
    #   IdentificationAgent veya EvaluatorAgent'a hiç dokunulmaz.

    # LSP (Liskov Substitution Principle):
    #   BaseModel'in yerine geçebilir; IdentificationAgent bu sınıfı
    #   BaseModel olarak kullanır, davranış beklentisi bozulmaz.

    # SRP: Sınıflandırma kafası (forward_train) yalnızca eğitimde kullanılır;
    #   inference'ta forward() ile saf embedding alınır.
    """

    def __init__(self, num_classes: int) -> None:
        """
        EfficientNet-B0'ı pretrained ağırlıklarla yükler, embedding head ve
        classification head ekler.

        # DIP: num_classes dışarıdan inject edilir; sınıf veri setini bilmez.

        Args:
            num_classes: Eğitim setindeki birey sayısı (örn. 35).
        """
        super().__init__()

        # --- Backbone ---
        self.feature_extractor = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # Son classifier katmanını kaldır; sadece feature extractor kalsın
        self.feature_extractor.classifier = nn.Identity()

        # --- Embedding Head ---
        # Linear(1280→512) → BatchNorm → ReLU → Dropout → Linear(512→EMBEDDING_DIM)
        # EMBEDDING_DIM config'den gelir — magic number yok
        self._embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, cfg.EMBEDDING_DIM),
        )

        # --- Classification Head ---
        # Yalnızca eğitimde kullanılır; CrossEntropyLoss için ham logit üretir.
        # Inference'ta bu kafa devre dışı — forward() çağrılır.
        self.classifier = nn.Linear(cfg.EMBEDDING_DIM, num_classes)

    # ------------------------------------------------------------------
    # BaseModel soyut metodlarının implementasyonu
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference ileri beslemesi: feature extraction → embedding → L2 normalize.

        L2 normalize: gallery-query karşılaştırması için Euclidean mesafe
        normalize vektörlerde cosine similarity ile eşdeğer olur.

        Args:
            x: Giriş tensörü, shape [B, 3, 224, 224].

        Returns:
            L2-normalize edilmiş embedding, shape [B, EMBEDDING_DIM].
        """
        features = self.feature_extractor(x)
        embedding = self._embedding_head(features)
        return F.normalize(embedding, p=2, dim=1)

    def forward_train(self, x: torch.Tensor) -> torch.Tensor:
        """
        Eğitim ileri beslemesi: embedding üretir → classification head'e geçirir.

        CrossEntropyLoss ham logit bekler; softmax uygulanmamalıdır.

        Args:
            x: Giriş tensörü, shape [B, 3, 224, 224].

        Returns:
            Ham logit, shape [B, num_classes].
        """
        features = self.feature_extractor(x)     # [B, 1280]
        embedding = self._embedding_head(features) # [B, EMBEDDING_DIM]
        # Not: classification için normalize etmiyoruz — raw embedding daha kararlı
        return self.classifier(embedding)          # [B, num_classes]

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference modunda, gradyan hesaplamadan embedding üretir.

        Args:
            x: Giriş tensörü, shape [B, 3, 224, 224].

        Returns:
            L2-normalize edilmiş embedding, shape [B, EMBEDDING_DIM].
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)
