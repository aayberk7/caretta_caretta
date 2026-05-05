"""
message_bus.py — Ajanlar Arası Mesajlaşma Katmanı

# DIP (Dependency Inversion Principle):
#   Ajanlar birbirine doğrudan bağımlı değil; hepsi MessageBus soyutlamasına
#   bağımlıdır. Bu sayede bir ajanı değiştirmek diğer ajanları etkilemez.
#
# OCP (Open/Closed Principle):
#   Yeni bir topic veya abone eklemek mevcut MessageBus kodunu değiştirmez;
#   sadece subscribe() ile yeni bir dinleyici kaydedilir.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """
    Ajan iletişiminde taşınan veri birimi.

    Attributes:
        topic:      Mesajın hedef konusu (örn: "data.collected", "model.trained").
        sender:     Mesajı gönderen ajanın adı.
        payload:    Mesajın içeriği; herhangi bir Python nesnesi olabilir.
        timestamp:  Mesajın oluşturulduğu zaman (UTC).
    """

    topic: str
    sender: str
    payload: Any = None
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def __repr__(self) -> str:
        return (
            f"Message(topic={self.topic!r}, sender={self.sender!r}, "
            f"timestamp={self.timestamp.isoformat()})"
        )


# Abone callback imzası: Message alıp None döner
SubscriberCallback = Callable[[Message], None]


class MessageBus:
    """
    Publish-Subscribe (pub/sub) tabanlı merkezi mesaj veriyolu.

    # SRP (Single Responsibility Principle):
    #   Bu sınıfın tek sorumluluğu mesaj dağıtımıdır; iş mantığı içermez.
    #
    # DIP: Ajanlar somut ajan sınıflarına değil bu soyutlamaya bağlıdır.
    #   Orchestrator, ajanları MessageBus üzerinden koordine eder.

    Usage:
        bus = MessageBus()
        bus.subscribe("data.collected", my_agent.receive_message)
        bus.publish(Message(topic="data.collected", sender="DataCollectorAgent", payload={...}))
    """

    def __init__(self) -> None:
        # topic → [callback_list] eşlemesi; yeni topic otomatik oluşturulur
        self._subscribers: Dict[str, List[SubscriberCallback]] = defaultdict(list)
        self._message_history: List[Message] = []

    # ------------------------------------------------------------------
    # Abonelik yönetimi
    # ------------------------------------------------------------------

    def subscribe(self, topic: str, callback: SubscriberCallback) -> None:
        """
        Belirtilen topic'e yeni bir abone kaydeder.

        Args:
            topic:    Dinlenecek mesaj konusu.
            callback: Mesaj geldiğinde çağrılacak fonksiyon / metot.
        """
        self._subscribers[topic].append(callback)
        logger.debug("Subscribed to topic '%s': %s", topic, callback)

    def unsubscribe(self, topic: str, callback: SubscriberCallback) -> None:
        """
        Bir abonenin belirtilen topic'ten kaydını siler.

        Args:
            topic:    Aboneliği silinecek konu.
            callback: Kaldırılacak callback referansı.
        """
        if topic in self._subscribers:
            self._subscribers[topic] = [
                cb for cb in self._subscribers[topic] if cb != callback
            ]
            logger.debug("Unsubscribed from topic '%s': %s", topic, callback)

    # ------------------------------------------------------------------
    # Mesaj yayıncılığı
    # ------------------------------------------------------------------

    def publish(self, message: Message) -> None:
        """
        Bir mesajı ilgili topic abonelerine iletir.

        Mesaj geçmişe kaydedilir; abone yoksa sadece uyarı loglanır.

        Args:
            message: İletilecek Message nesnesi.
        """
        self._message_history.append(message)
        logger.info(
            "[BUS] %s → topic='%s'  payload_type=%s",
            message.sender,
            message.topic,
            type(message.payload).__name__,
        )

        subscribers = self._subscribers.get(message.topic, [])
        if not subscribers:
            logger.warning(
                "No subscribers for topic '%s' (sender: %s)",
                message.topic,
                message.sender,
            )
            return

        for callback in subscribers:
            try:
                callback(message)
            except Exception as exc:  # noqa: BLE001
                # Bir abonenin hatası diğer aboneleri etkilemez
                logger.error(
                    "Subscriber %s raised an error on topic '%s': %s",
                    callback,
                    message.topic,
                    exc,
                    exc_info=True,
                )

    # ------------------------------------------------------------------
    # Yardımcı metodlar
    # ------------------------------------------------------------------

    def get_history(self, topic: str | None = None) -> List[Message]:
        """
        Mesaj geçmişini döner; topic verilirse sadece o topic'in mesajları.

        Args:
            topic: Filtrelenecek topic adı. None ise tüm geçmiş döner.

        Returns:
            Mesaj listesi (kronolojik sıra).
        """
        if topic is None:
            return list(self._message_history)
        return [m for m in self._message_history if m.topic == topic]

    def get_subscriber_count(self, topic: str) -> int:
        """Belirtilen topic'e kaç abonenin kayıtlı olduğunu döner."""
        return len(self._subscribers.get(topic, []))

    def clear_history(self) -> None:
        """Test ortamlarında kullanım için mesaj geçmişini temizler."""
        self._message_history.clear()
        logger.debug("Message history cleared.")


# ---------------------------------------------------------------------------
# Standart topic sabitleri — magic string kullanımını önler
# ---------------------------------------------------------------------------
class Topics:
    """
    # Clean Code: Magic string'leri önlemek için topic adları burada sabitlenir.
    # Yanlış yazılmış bir topic adı IDE tarafından yakalanabilir.
    """

    # DataCollectorAgent çıktıları
    DATA_COLLECTED      = "data.collected"       # Ham veri + crop metadata hazır
    DATA_VALIDATED      = "data.validated"       # Dosya doğrulama tamamlandı

    # PreprocessorAgent çıktıları
    DATA_PREPROCESSED   = "data.preprocessed"   # Tensor'lar hazır, split yapıldı

    # IdentificationAgent çıktıları
    MODEL_TRAINED       = "model.trained"        # Eğitim tamamlandı
    MODEL_EVALUATED     = "model.evaluated"      # Test seti inference bitti

    # EvaluatorAgent çıktıları
    EVALUATION_DONE     = "evaluation.done"      # Metrikler hesaplandı

    # ReportAgent çıktıları
    REPORT_SAVED        = "report.saved"         # Rapor diske yazıldı

    # Genel sistem olayları
    PIPELINE_STARTED    = "pipeline.started"
    PIPELINE_FINISHED   = "pipeline.finished"
    AGENT_ERROR         = "agent.error"          # Herhangi bir ajanda hata
