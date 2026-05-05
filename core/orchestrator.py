"""
orchestrator.py — Pipeline Koordinatörü

# DIP (Dependency Inversion Principle):
#   Orchestrator somut ajan sınıflarına değil BaseAgent soyutlamasına bağımlıdır.
#   self._agents listesi BaseAgent tipinde tutulur; hangi somut sınıfın
#   kullanıldığını Orchestrator bilmek zorunda değildir.

# OCP (Open/Closed Principle):
#   Yeni ajan eklemek için self._agents.append(...) yeterlidir.
#   Mevcut Orchestrator kodu değiştirilmez; sadece genişletilir.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from agents.base_agent import BaseAgent
from agents.data_collector_agent import DataCollectorAgent
from agents.evaluator_agent import EvaluatorAgent
from agents.identification_agent import IdentificationAgent
from agents.preprocessor_agent import PreprocessorAgent
from agents.report_agent import ReportAgent
from core.message_bus import Message, MessageBus, Topics

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Tüm ajanları oluşturur, MessageBus'a bağlar ve pipeline'ı başlatır.

    # DIP: self._agents: List[BaseAgent] — somut tipler değil soyutlama.
    #   Orchestrator herhangi bir ajanın iç çalışma mantığını bilmez;
    #   sadece var olduklarını ve BaseAgent sözleşmesini uyguladıklarını bilir.

    # SRP: Orchestrator'ın tek sorumluluğu ajanları wiring etmek ve
    #   pipeline'ı tetiklemektir. İş mantığı hiçbir ajanda bulunmaz.
    """

    def __init__(self) -> None:
        """
        MessageBus'u ve tüm ajanları oluşturur.

        # OCP: Yeni ajan eklemek için sadece bu metoda yeni satır eklenir;
        #   mevcut ajanların kodu, run() ve diğer metodlar değişmez.

        # DIP: Her ajan bus'u constructor'dan alır (dependency injection);
        #   kendi MessageBus örneğini oluşturmaz.
        """
        self._bus: MessageBus = MessageBus()

        # # DIP: BaseAgent listesi — somut tipler bu seviyede önemsizdir
        self._agents: List[BaseAgent] = []

        # MODEL_TRAINED mesajı, EvaluatorAgent henüz oluşturulmadan önce
        # yayınlandığı için burada önbelleğe alınır. _init_evaluator çağrıldığında
        # bu mesaj EvaluatorAgent'a manuel olarak iletilir.
        self._pending_model_message: Optional[Message] = None

        # --- Ajan oluşturma sırası önemli: ReportAgent önce gelir ---
        # ReportAgent ilk subscribe eden olmalı; diğer ajanların yayınladığı
        # olayları kaçırmaması için pipeline başlamadan hazır olması gerekir.

        report_agent = ReportAgent(self._bus)
        self._agents.append(report_agent)

        data_agent = DataCollectorAgent(self._bus)
        self._agents.append(data_agent)

        preprocessor = PreprocessorAgent(self._bus)
        self._agents.append(preprocessor)

        identification = IdentificationAgent(self._bus)
        self._agents.append(identification)

        # EvaluatorAgent geç başlatma: test_loader ve train_loader ancak
        # DATA_PREPROCESSED mesajı gelince belli olur. Orchestrator bu
        # mesajı dinler ve o anda EvaluatorAgent'ı oluşturur.
        # # SRP: Geç başlatma mantığı _init_evaluator()'da izole edildi.
        self._bus.subscribe(Topics.DATA_PREPROCESSED, self._init_evaluator)

        # MODEL_TRAINED mesajını önbelleğe almak için subscribe ol.
        # EvaluatorAgent bu mesajı kaçırdığı için Orchestrator tarafından
        # saklanıp daha sonra manuel inject edilir.
        self._bus.subscribe(Topics.MODEL_TRAINED, self._on_model_trained)

        logger.info("Orchestrator başlatıldı. Ajan sayısı: %d", len(self._agents))

    # ------------------------------------------------------------------
    # Public metodlar
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        PIPELINE_STARTED mesajını yayınlayarak zinciri başlatır.

        Sonraki akış tamamen MessageBus üzerinden ajanlar arası otomatik
        mesajlaşmayla gerçekleşir:

            PIPELINE_STARTED
                → DataCollectorAgent.run()
                    → DATA_COLLECTED
                        → PreprocessorAgent.run()
                            → DATA_PREPROCESSED
                                → IdentificationAgent.run()
                                    → MODEL_TRAINED
                                        → EvaluatorAgent.run()
                                            → EVALUATION_DONE
                                                → ReportAgent (tüm raporları yazar)
        """
        logger.info("=== Pipeline başlatılıyor ===")
        self._bus.publish(
            Message(
                topic=Topics.PIPELINE_STARTED,
                sender="Orchestrator",
                payload={"info": "Pipeline başlatıldı"},
            )
        )
        logger.info("=== Pipeline zinciri tamamlandı ===")

    def get_agent(self, name: str) -> BaseAgent:
        """
        İsme göre ajan döndürür.

        # LSP (Liskov Substitution Principle):
        #   Dönen nesne BaseAgent tipindedir; çağıran taraf somut tipi bilmez
        #   ve bilmek zorunda da değildir. Her BaseAgent alt sınıfı burada
        #   şeffaf biçimde kullanılabilir.

        Args:
            name: Ajanın adı (örn. "DataCollectorAgent").

        Returns:
            İsme karşılık gelen BaseAgent örneği.

        Raises:
            ValueError: Belirtilen isimde ajan bulunamazsa.
        """
        for agent in self._agents:
            if agent.name == name:
                return agent
        raise ValueError(f"'{name}' adında ajan bulunamadı.")

    def get_all_agents(self) -> List[BaseAgent]:
        """
        Tüm kayıtlı ajanları BaseAgent listesi olarak döndürür.

        # DIP: Liste BaseAgent tipinde — çağıran somut sınıfları bilmez.
        """
        return list(self._agents)

    # ------------------------------------------------------------------
    # Private metodlar
    # ------------------------------------------------------------------

    def _on_model_trained(self, message: Message) -> None:
        """
        MODEL_TRAINED mesajını önbelleğe alır.

        EvaluatorAgent, bu mesaj yayınlandığında henüz var olmadığı için
        subscription üzerinden alamaz. Orchestrator burada mesajı saklar;
        _init_evaluator() tarafından EvaluatorAgent oluşturulunca inject edilir.

        Args:
            message: IdentificationAgent'tan gelen MODEL_TRAINED mesajı.
        """
        self._pending_model_message = message
        logger.debug(
            "_on_model_trained: MODEL_TRAINED mesajı önbelleğe alındı "
            "(sender=%s).",
            message.sender,
        )

    def _init_evaluator(self, message: Message) -> None:
        """
        DATA_PREPROCESSED mesajı gelince EvaluatorAgent'ı geç oluşturur.

        # SRP: Geç başlatma mantığı bu metoda izole edildi; __init__ ve
        #   run() sade kalır.

        # DIP: EvaluatorAgent, loader'ları constructor'dan alır (DI);
        #   Orchestrator loader'ları mesajdan okuyup inject eder.

        Args:
            message: PreprocessorAgent'tan gelen DATA_PREPROCESSED mesajı.
        """
        payload = message.payload

        train_loader = payload.get("train_loader")
        test_loader  = payload.get("test_loader")

        if train_loader is None or test_loader is None:
            logger.error(
                "_init_evaluator: payload'da train_loader veya test_loader yok!"
            )
            return

        evaluator = EvaluatorAgent(
            bus=self._bus,
            test_loader=test_loader,
            train_loader=train_loader,
        )
        self._agents.append(evaluator)
        logger.info(
            "EvaluatorAgent geç başlatıldı ve pipeline'a eklendi. "
            "Toplam ajan sayısı: %d",
            len(self._agents),
        )

        # EvaluatorAgent, MODEL_TRAINED mesajı yayınlandıktan sonra
        # oluşturulduğu için mesajı subscription üzerinden alamaz.
        # Önbelleğe alınan mesajı doğrudan inject ederek evaluation'ı tetikle.
        if self._pending_model_message is not None:
            logger.info(
                "EvaluatorAgent mesajı kaçırdı; MODEL_TRAINED manuel inject ediliyor."
            )
            evaluator.receive_message(self._pending_model_message)
        else:
            logger.warning(
                "_init_evaluator: _pending_model_message henüz yok; "
                "evaluation tetiklenemedi."
            )
