"""
base_model.py — Soyut Temel Model Sınıfı

# OCP (Open/Closed Principle):
#   Yeni bir model eklemek (ResNet, ViT vb.) bu dosyayı değiştirmez.
#   Sadece BaseModel genişletilerek yeni bir alt sınıf yazılır.

# DIP (Dependency Inversion Principle):
#   IdentificationAgent somut model sınıflarına (EmbeddingModel vb.) değil
#   bu soyutlamaya bağımlıdır. Bu sayede model değişimi ajana hiç dokunmadan
#   gerçekleşir.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """
    Sistemdeki tüm model sınıflarının türeyeceği soyut temel sınıf.

    Neden soyut?
        Somut implementasyon detayları (backbone seçimi, embedding boyutu,
        loss stratejisi) alt sınıflara aittir. BaseModel yalnızca ortak
        arayüzü garantiler; böylece IdentificationAgent hangi model
        kullanıldığını bilmeden çalışabilir.

    # OCP: Bu sınıf kapalıdır (değiştirilmez). Yeni davranış kazandırmak
    #   için genişletilir (yeni alt sınıf yazılır).

    # DIP: Orchestrator ve IdentificationAgent bu soyutlamayı kullanır;
    #   EmbeddingModel gibi somut sınıfları doğrudan import etmez.
    """

    # ------------------------------------------------------------------
    # Soyut metodlar — alt sınıflar uygulamak ZORUNDA
    # ------------------------------------------------------------------

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        İleri besleme geçişi.

        Args:
            x: Giriş tensörü, shape [B, C, H, W].

        Returns:
            Model çıktısı (embedding vektörü veya logit).
        """
        ...

    @abstractmethod
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference modunda L2-normalize edilmiş embedding üretir.

        Args:
            x: Giriş tensörü, shape [B, C, H, W].

        Returns:
            Normalize edilmiş embedding, shape [B, EMBEDDING_DIM].
        """
        ...

    # ------------------------------------------------------------------
    # Default implementasyonlar — alt sınıflar override edebilir
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """
        Model ağırlıklarını diske kaydeder.

        Alt sınıflar özel metadata kaydetmek isterse override edebilir,
        ancak basit kullanım için bu implementasyon yeterlidir.

        Args:
            path: Kaydedilecek .pth dosyasının tam yolu.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: Path, device: torch.device | None = None) -> None:
        """
        Daha önce kaydedilmiş ağırlıkları yükler.

        Args:
            path:   Yüklenecek .pth dosyasının tam yolu.
            device: Ağırlıkların yükleneceği cihaz; None ise CPU.
        """
        device = device or torch.device("cpu")
        state = torch.load(Path(path), map_location=device)
        self.load_state_dict(state)
