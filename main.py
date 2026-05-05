"""
main.py — Sistem Giriş Noktası

Caretta Caretta Re-Identification pipeline'ını başlatır.
Loglama yapılandırmasından sonra Orchestrator'ı çalıştırır.
"""

from __future__ import annotations

import logging

from core.orchestrator import Orchestrator
from utils.logger import configure_logging


def setup_logging() -> None:
    """
    Uygulama genelinde loglama konfigürasyonunu kurar.

    # SRP: Loglama kurulumu utils/logger.py'a delege edilir;
    #   main.py bu detayı bilmez, sadece configure_logging() çağırır.
    """
    configure_logging()


def main() -> None:
    """
    Pipeline giriş noktası.

    1. Loglama yapılandır
    2. Orchestrator oluştur (ajanlar wire edilir)
    3. Pipeline'ı başlat (PIPELINE_STARTED → zincir otomatik çalışır)
    """
    setup_logging()
    logger = logging.getLogger("main")

    logger.info("=" * 60)
    logger.info("  Caretta Caretta Kimlik Tanımlama Sistemi Başlatılıyor")
    logger.info("=" * 60)

    orchestrator = Orchestrator()
    orchestrator.run()

    logger.info("=" * 60)
    logger.info("  Pipeline Tamamlandı")
    logger.info("  Raporlar: reports/ dizininde")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
