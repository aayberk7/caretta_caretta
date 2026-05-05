"""
logger.py — Merkezi Loglama Konfigürasyonu

# SRP (Single Responsibility Principle):
#   Loglama kurulumu tek bir yerde tanımlanır; main.py bunu çağırır.
#   Format, seviye ve hedefler (konsol / dosya) buradan yönetilir.
#   Hiçbir ajan bu modülü import etmez; logging.getLogger() ile kendi
#   logger'larını alırlar.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import core.config as cfg

# Tüm handler'lar için ortak format: zaman | logger adı | seviye | mesaj
_LOG_FORMAT = "%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    log_level: str = cfg.LOG_LEVEL,
    log_file: Optional[Path] = None,
) -> None:
    """
    Hem konsola hem dosyaya yazan logging konfigürasyonunu kurar.

    # SRP: Loglama altyapısı tek noktada yapılandırılır. Değişiklik
    #   gerektiren tek yer burasıdır; diğer modüller etkilenmez.

    Konsol: INFO seviyesi ve üzeri, renkli değil (CI uyumlu).
    Dosya : Tüm log seviyeleri, UTF-8 kodlaması, append modunda.

    Args:
        log_level: Python logging seviyesi (örn. "INFO", "DEBUG").
                   config.LOG_LEVEL varsayılan.
        log_file:  Log dosyasının yolu; None ise sadece konsola yazılır.
    """
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    # Root logger'ı sıfırla — çift kayıt oluşmaması için
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(numeric_level)

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # --- Konsol handler ---
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # --- Dosya handler (isteğe bağlı) ---
    resolved_log_file = log_file or (cfg.REPORTS_PATH / cfg.PROCESS_LOG_FILE)
    _add_file_handler(root_logger, resolved_log_file, formatter, numeric_level)

    logging.getLogger(__name__).info(
        "Loglama yapılandırıldı — seviye: %s, dosya: %s",
        log_level,
        resolved_log_file,
    )


def _add_file_handler(
    logger: logging.Logger,
    log_file: Path,
    formatter: logging.Formatter,
    level: int,
) -> None:
    """
    Dosya handler'ı root logger'a ekler.

    Hedef dizin yoksa oluşturulur. Mevcut dosyaya append edilir.

    Args:
        logger:    Hedef logger nesnesi.
        log_file:  Log dosyasının tam yolu.
        formatter: Uygulanacak Formatter nesnesi.
        level:     Loglama seviyesi.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
