"""
base_agent.py — Tüm Ajanların Türeyeceği Soyut Temel Sınıf

# OCP (Open/Closed Principle):
#   Yeni bir ajan eklemek bu sınıfı değiştirmez; sadece BaseAgent'ı genişletir.
#   Mevcut ajanlar dokunulmadan yeni davranış sisteme eklenebilir.
#
# LSP (Liskov Substitution Principle):
#   Tüm ajanlar BaseAgent'ın yerine geçebilir. Orchestrator, somut ajan
#   sınıfları yerine BaseAgent tipini kullanır; hiçbir davranış bozulmaz.
#
# ISP (Interface Segregation Principle):
#   Ajanlar yalnızca run() ve receive_message() metodlarını uygulamak zorunda.
#   Gereksiz yükümlülük yok; her ajan sadece kendi işini tanımlar.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

from core.message_bus import Message, MessageBus


class BaseAgent(ABC):
    """
    Sistemdeki tüm ajanların türeyeceği soyut temel sınıf.

    # DIP (Dependency Inversion Principle):
    #   Orchestrator somut ajan sınıflarına değil bu soyutlamaya bağımlıdır.
    #   MessageBus bağımlılığı constructor injection ile alınır; ajan kendi
    #   bus örneğini yaratmaz.

    Attributes:
        name:    Ajanın benzersiz adı (loglarda ve mesajlarda kullanılır).
        bus:     Ajanlar arası iletişim için MessageBus referansı.
        logger:  Ajan adıyla yapılandırılmış Python logger nesnesi.
    """

    def __init__(self, name: str, bus: MessageBus) -> None:
        """
        Args:
            name: Ajanın okunabilir adı (örn: "DataCollectorAgent").
            bus:  Merkezi MessageBus örneği (DI ile dışarıdan verilir).
        """
        self.name: str = name
        self.bus: MessageBus = bus
        self.logger: logging.Logger = logging.getLogger(name)
        self._is_running: bool = False

    # ------------------------------------------------------------------
    # Soyut arayüz — alt sınıflar bu metodları uygulamak ZORUNDA
    # ------------------------------------------------------------------

    @abstractmethod
    def run(self) -> None:
        """
        Ajanın ana iş döngüsünü başlatır.

        # SRP: Her alt sınıf bu metodu kendi tek sorumluluğu için uygular.
        #   DataCollectorAgent sadece veri toplar, model bilmez.
        #   PreprocessorAgent sadece normalize eder, CSV okumaz.

        Raises:
            NotImplementedError: Alt sınıf bu metodu uygulamadıysa.
        """
        ...

    @abstractmethod
    def receive_message(self, message: Message) -> None:
        """
        MessageBus'tan gelen mesajları işler.

        # DIP: Ajan, diğer ajanları doğrudan çağırmak yerine bus üzerinden
        #   gelen Message nesnelerini dinler. Gönderici kim olursa olsun
        #   alıcı sadece mesaj içeriğini bilir.

        Args:
            message: Bus tarafından iletilen Message nesnesi.

        Raises:
            NotImplementedError: Alt sınıf bu metodu uygulamadıysa.
        """
        ...

    # ------------------------------------------------------------------
    # Ortak yardımcı metodlar — alt sınıflar override edebilir
    # ------------------------------------------------------------------

    def publish(self, topic: str, payload=None) -> None:
        """
        MessageBus'a kısa yoldan mesaj yayınlar.

        Her seferinde Message nesnesi oluşturmaktan kaçınmak için
        convenience wrapper; sender adı otomatik eklenir.

        Args:
            topic:   Mesajın hedef konusu (Topics sabitlerinden kullanın).
            payload: Gönderilecek veri; herhangi bir Python nesnesi.
        """
        message = Message(topic=topic, sender=self.name, payload=payload)
        self.bus.publish(message)

    def subscribe(self, topic: str) -> None:
        """
        receive_message metodunu belirtilen topic'e abone eder.

        Ajanlar genellikle __init__ içinde bu metodu çağırarak
        ilgili topic'leri dinlemeye başlar.

        Args:
            topic: Dinlenecek mesaj konusu.
        """
        self.bus.subscribe(topic, self.receive_message)
        self.logger.debug("Subscribed to topic: %s", topic)

    def log_step(self, step: str, detail: Optional[str] = None) -> None:
        """
        Adım bazlı loglama için tutarlı format sağlar.

        ReportAgent bu logları process_log.txt'e aktarmak için dinler.

        Args:
            step:   Yapılan adımın kısa açıklaması.
            detail: Opsiyonel ek bilgi (dosya adı, sayı vb.).
        """
        if detail:
            self.logger.info("[%s] %s — %s", self.name, step, detail)
        else:
            self.logger.info("[%s] %s", self.name, step)

    def handle_error(self, error: Exception, context: str = "") -> None:
        """
        Hata durumunu loglar ve bus'a yayınlar.

        # SRP: Hata yayımlama mantığı tek yerde; alt sınıflar try/except
        #   içinde bu metodu çağırır, boilerplate tekrar etmez.

        Args:
            error:   Yakalanan istisna.
            context: Hatanın oluştuğu bağlam açıklaması.
        """
        from core.message_bus import Topics  # döngüsel import'u önlemek için

        self.logger.error(
            "[%s] ERROR in %s: %s", self.name, context or "unknown context", error,
            exc_info=True,
        )
        self.publish(
            topic=Topics.AGENT_ERROR,
            payload={"agent": self.name, "context": context, "error": str(error)},
        )

    # ------------------------------------------------------------------
    # Durum kontrolü
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Ajanın aktif çalışıp çalışmadığını döner."""
        return self._is_running

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
