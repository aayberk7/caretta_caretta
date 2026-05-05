"""
models package — public API

# OCP: Yeni model sınıfları bu pakete eklenir; mevcut import'lar değişmez.
# DIP: Dışarıdan kullananlar BaseModel soyutlamasını import eder,
#       somut sınıflara doğrudan bağımlı olmaz.
"""

from models.base_model import BaseModel
from models.siamese_model import EmbeddingModel

__all__ = [
    "BaseModel",
    "EmbeddingModel",
]
