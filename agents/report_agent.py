"""
report_agent.py — Raporlama Ajanı

# SRP (Single Responsibility Principle):
#   Bu ajanın tek sorumluluğu diğer ajanlardan gelen olayları dinleyip
#   reports/ klasörüne metin tabanlı raporlar yazmaktır.
#   NE YAPMADIĞI:
#     - Hiçbir hesaplama yapmaz (metrik, loss, mesafe)
#     - Model bilmez, tensor işlemez
#     - Görsel okumaz, CSV parse etmez
#     - Veri dönüşümü uygulamaz
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List

import core.config as cfg
from agents.base_agent import BaseAgent
from core.message_bus import Message, MessageBus, Topics


class ReportAgent(BaseAgent):
    """
    Sistemdeki tüm ajanları dinleyip reports/ klasörüne dört dosya üretir:
        - process_log.txt       → adım adım çalışma logu
        - training_report.txt   → epoch detayları ve eğitim özeti
        - evaluation_report.txt → test metrikleri ve performans özeti
        - design_decisions.md   → SOLID & Clean Code gerekçeleri

    # SRP: Sadece yazar, hesaplamaz. Diğer ajanların çıktılarını raporlar.
    # DIP: bus inject edilir; ajan kendi MessageBus'ını oluşturmaz.
    # OCP: Yeni bir topic eklemek için sadece yeni bir _log_* metodu eklenir,
    #   receive_message'a bir dal eklenir; mevcut metodlar dokunulmaz.
    """

    def __init__(self, bus: MessageBus) -> None:
        """
        # DIP (Dependency Inversion Principle):
        #   bus dışarıdan inject edilir; ReportAgent bağımlılığını kendisi
        #   yaratmaz. Test ortamında mock bus ile kolayca izole edilebilir.

        Args:
            bus: Merkezi MessageBus örneği.
        """
        super().__init__("ReportAgent", bus)

        # Rapor dizini yoksa oluştur
        cfg.REPORTS_PATH.mkdir(parents=True, exist_ok=True)

        # Tüm pipeline boyunca biriken adım logları; sonunda tek seferde yazılır
        self._process_log: List[str] = []

        # Reaktif ajan — ilgili tüm topic'lere abone ol
        self.subscribe(Topics.DATA_COLLECTED)
        self.subscribe(Topics.DATA_PREPROCESSED)
        self.subscribe(Topics.MODEL_TRAINED)
        self.subscribe(Topics.EVALUATION_DONE)
        self.subscribe(Topics.AGENT_ERROR)

    # ------------------------------------------------------------------
    # Soyut metodların implementasyonu
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        ReportAgent reaktif çalışır; run() doğrudan çağrılmaz.
        Olaylar receive_message() üzerinden tetiklenir.
        """
        pass  # Reaktif ajan; Orchestrator bu metodu çağırmaz

    def receive_message(self, message: Message) -> None:
        """
        Bus'tan gelen mesajları ilgili log metoduna yönlendirir.

        # OCP (Open/Closed Principle):
        #   Yeni bir topic eklemek için sadece aşağıya yeni bir dal ve
        #   yeni bir _log_* metodu eklenir. Mevcut dallar değiştirilmez;
        #   bu metod genişletilir, kapalı olmaya devam eder.

        Args:
            message: MessageBus'tan iletilen Message nesnesi.
        """
        dispatch = {
            Topics.DATA_COLLECTED:   self._log_data_collection,
            Topics.DATA_PREPROCESSED: self._log_preprocessing,
            Topics.MODEL_TRAINED:    self._log_training,
            Topics.EVALUATION_DONE:  self._log_evaluation,
            Topics.AGENT_ERROR:      self._log_error,
        }
        handler = dispatch.get(message.topic)
        if handler:
            handler(message.payload)
        else:
            import logging
            logging.getLogger(self.name).debug(
                "Bilinmeyen topic yoksayıldı: %s", message.topic
            )

    # ------------------------------------------------------------------
    # Veri toplama logu
    # ------------------------------------------------------------------

    def _log_data_collection(self, payload: dict) -> None:
        """
        DATA_COLLECTED olayını process_log'a ekler.

        Args:
            payload: DataCollectorAgent'tan gelen payload.
        """
        total    = payload.get("total_images", "?")
        failed   = payload.get("failed_images", "?")
        turtles  = len(payload.get("turtle_ids", []))

        entry = (
            f"[{_now()}] DataCollector — "
            f"{total} görsel işlendi, {failed} başarısız, {turtles} birey"
        )
        self._process_log.append(entry)
        self.log_step("_log_data_collection", entry)

    # ------------------------------------------------------------------
    # Ön işleme logu
    # ------------------------------------------------------------------

    def _log_preprocessing(self, payload: dict) -> None:
        """
        DATA_PREPROCESSED olayını process_log'a ekler.

        Args:
            payload: PreprocessorAgent'tan gelen payload.
        """
        train_n = len(payload.get("train_turtles", []))
        val_n   = len(payload.get("val_turtles", []))
        test_n  = len(payload.get("test_turtles", []))

        entry = (
            f"[{_now()}] Preprocessor — "
            f"Train: {train_n} birey | Val: {val_n} birey | Test: {test_n} birey"
        )
        self._process_log.append(entry)
        self.log_step("_log_preprocessing", entry)

    # ------------------------------------------------------------------
    # Eğitim raporu
    # ------------------------------------------------------------------

    def _log_training(self, payload: dict) -> None:
        """
        MODEL_TRAINED olayını alır; training_report.txt dosyasını yazar
        ve process_log'a kısa özet ekler.

        Args:
            payload: IdentificationAgent'tan gelen payload.
        """
        history    = payload.get("train_history", [])
        best_epoch = payload.get("best_epoch", "?")
        device     = payload.get("device", "?")

        best_val = "?"
        if history:
            best_record = min(history, key=lambda r: r.get("val_loss", float("inf")))
            best_val = f"{best_record.get('val_loss', '?'):.4f}"

        lines: List[str] = [
            "=== EĞİTİM RAPORU ===",
            f"Tarih          : {_now()}",
            f"Cihaz          : {device}",
            f"Toplam Epoch   : {len(history)}",
            f"En İyi Epoch   : {best_epoch}",
            f"En İyi Val Loss: {best_val}",
            "",
            "EPOCH DETAYLARI:",
        ]

        total_epochs = len(history)
        for record in history:
            ep  = record.get("epoch", "?")
            tl  = record.get("train_loss", 0.0)
            vl  = record.get("val_loss", 0.0)
            lines.append(
                f"Epoch {ep:>3}/{total_epochs} | "
                f"Train Loss: {tl:.4f} | Val Loss: {vl:.4f}"
            )

        self._write_report(cfg.TRAINING_LOG_FILE, lines)

        # Process log özeti
        summary = (
            f"[{_now()}] IdentificationAgent — Eğitim tamamlandı. "
            f"Epoch={len(history)}, BestEpoch={best_epoch}, BestValLoss={best_val}"
        )
        self._process_log.append(summary)
        self.log_step("_log_training", summary)

    # ------------------------------------------------------------------
    # Değerlendirme raporu
    # ------------------------------------------------------------------

    def _log_evaluation(self, payload: dict) -> None:
        """
        EVALUATION_DONE olayını alır; evaluation_report.txt yazar,
        ardından process_log ve design_decisions.md'yi diske kaydeder.

        Bu metodun son çağrılan rapor metodu olması beklenir; pipeline
        burada tamamlanmış sayılır.

        Args:
            payload: EvaluatorAgent'tan gelen payload.
        """
        acc       = payload.get("accuracy", 0.0)
        prec      = payload.get("precision", 0.0)
        rec       = payload.get("recall", 0.0)
        f1        = payload.get("f1", 0.0)
        thr_acc   = payload.get("threshold_accuracy", 0.0)
        cm        = payload.get("confusion_matrix")
        true_lbl  = payload.get("true_labels")
        pred_lbl  = payload.get("predictions")

        # Confusion matrix özeti: doğru sınıflandırılan eleman sayısı
        correct = _cm_correct(cm)
        total   = len(true_lbl) if true_lbl is not None else "?"

        hedef = "BAŞARILI ✓" if acc >= 0.60 else "BAŞARISIZ ✗"

        lines: List[str] = [
            "=== DEĞERLENDİRME RAPORU ===",
            f"Tarih             : {_now()}",
            "",
            "PERFORMANS METRİKLERİ:",
            f"Accuracy          : %{acc * 100:.2f}  ← hedef %60+, {hedef}",
            f"Precision         : {prec:.4f} (macro)",
            f"Recall            : {rec:.4f} (macro)",
            f"F1 Score          : {f1:.4f} (macro)",
            f"Threshold Accuracy: %{thr_acc * 100:.2f}",
            "",
            "CONFUSION MATRIX (özet):",
            f"Doğru sınıflandırılan: {correct} / {total}",
            "(Tam 50×50 matris training loglarında mevcuttur.)",
        ]

        self._write_report(cfg.EVALUATION_LOG_FILE, lines)

        eval_entry = (
            f"[{_now()}] EvaluatorAgent — "
            f"Accuracy: %{acc * 100:.2f} | F1: {f1:.4f} | {hedef}"
        )
        self._process_log.append(eval_entry)
        self.log_step("_log_evaluation", eval_entry)

        # Pipeline tamamlandı — kalıcı dosyaları diske yaz
        self._save_process_log()
        self._save_design_decisions()

    # ------------------------------------------------------------------
    # Hata logu
    # ------------------------------------------------------------------

    def _log_error(self, payload: dict) -> None:
        """
        AGENT_ERROR olayını process_log'a ekler.

        Args:
            payload: BaseAgent.handle_error() tarafından oluşturulan payload.
        """
        agent   = payload.get("agent", "?")
        context = payload.get("context", "?")
        error   = payload.get("error", "?")

        entry = (
            f"[{_now()}] HATA — Ajan: {agent}, "
            f"Bağlam: {context}, Hata: {error}"
        )
        self._process_log.append(entry)
        self.log_step("_log_error", entry)

    # ------------------------------------------------------------------
    # Diske yazma metodları
    # ------------------------------------------------------------------

    def _write_report(self, filename: str, lines: List[str]) -> None:
        """
        Satır listesini reports/{filename} olarak diske yazar (overwrite).

        Args:
            filename: Dosya adı (sadece isim, yol değil).
            lines:    Yazılacak satırların listesi.
        """
        target = cfg.REPORTS_PATH / filename
        target.write_text("\n".join(lines), encoding="utf-8")
        self.log_step("_write_report", f"Rapor yazıldı: {target.name}")

    def _save_process_log(self) -> None:
        """
        Biriken tüm process_log satırlarını reports/process_log.txt'e yazar.
        Dosya her çağrıda overwrite edilir — append değil.
        """
        target = cfg.REPORTS_PATH / cfg.PROCESS_LOG_FILE
        target.write_text("\n".join(self._process_log), encoding="utf-8")
        self.log_step("_save_process_log", f"Process log yazıldı ({len(self._process_log)} satır)")

    def _save_design_decisions(self) -> None:
        """
        SOLID ve Clean Code tasarım kararlarını açıklayan sabit markdown
        içeriğini reports/design_decisions.md dosyasına yazar.
        """
        content = _DESIGN_DECISIONS_MD
        target = cfg.REPORTS_PATH / cfg.DESIGN_DOC_FILE
        target.write_text(content, encoding="utf-8")
        self.log_step("_save_design_decisions", "design_decisions.md yazıldı")


# ===========================================================================
# Modül düzeyinde yardımcılar — sınıf dışı, bağımsız
# ===========================================================================

def _now() -> str:
    """Mevcut zamanı okunabilir formatta döndürür."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _cm_correct(cm) -> int:
    """
    Confusion matrix'in köşegen toplamını (doğru tahminler) döndürür.

    Args:
        cm: numpy ndarray veya None.

    Returns:
        Köşegen toplamı; cm None ise 0.
    """
    if cm is None:
        return 0
    try:
        # numpy import'u sadece bu yardımcı fonksiyonda; numpy bağımlılığını
        # modül düzeyinden uzak tutmak için lazy import
        import numpy as np  # noqa: PLC0415
        return int(np.trace(cm))
    except Exception:  # noqa: BLE001
        return 0


# ===========================================================================
# Design decisions markdown içeriği — sabit, hardcoded
# ===========================================================================

_DESIGN_DECISIONS_MD = """\
# Tasarım Kararları

Bu belge, Caretta Caretta Re-Identification sisteminin mimari ve kod kalitesi
kararlarını belgeler. Her karar Clean Code ve SOLID prensipleri çerçevesinde
gerekçelendirilmiştir.

---

## SOLID Prensipleri

### S — Single Responsibility Principle (Tek Sorumluluk)

Her ajan ve sınıf yalnızca tek bir sorumluluğa sahiptir:

| Sınıf | Sorumluluk | Ne YAPMAZ |
|---|---|---|
| `DataCollectorAgent` | CSV okur, bbox ile crop eder | Model bilmez, normalize etmez |
| `PreprocessorAgent` | Normalize eder, split yapar, DataLoader üretir | CSV okumaz, eğitmez |
| `IdentificationAgent` | Modeli eğitir, embedding üretir | Metrik hesaplamaz, rapor yazmaz |
| `EvaluatorAgent` | Test metriklerini hesaplar | Model eğitmez, veri okumaz |
| `ReportAgent` | Raporları diske yazar | Hiçbir hesaplama yapmaz |
| `MessageBus` | Mesaj dağıtımı yapar | İş mantığı içermez |
| `TripletLoss` | Loss değerini hesaplar | Model parametrelerini bilmez |
| `TripletDataset` | Triplet örnekleme yapar | Transform uygulamaz |

### O — Open/Closed Principle (Açık/Kapalı)

Sistem genişlemeye açık, değişikliğe kapalıdır:

- **Yeni ajan eklemek**: `BaseAgent` genişletilir; mevcut ajanlar ve
  `Orchestrator` değiştirilmez.
- **Yeni model eklemek**: `BaseModel` genişletilir; `IdentificationAgent`
  constructor'ına inject edilir, ajan kodu dokunulmaz.
- **Yeni augmentation eklemek**: `PreprocessorAgent._build_transform()`
  listesine yeni `transforms.*` eklenir; mevcut adımlar değişmez.
- **Yeni rapor topic'i eklemek**: `ReportAgent.receive_message()`'a yeni
  dal ve yeni `_log_*` metodu eklenir; mevcut metodlar değişmez.

### L — Liskov Substitution Principle (Liskov Yerine Geçme)

Tüm ajanlar `BaseAgent`'ın yerine geçebilir:

- `Orchestrator` ajanları `BaseAgent` tipiyle tutar; somut sınıf adını bilmez.
- `BaseAgent.run()` ve `receive_message()` sözleşmesi tüm alt sınıflarda
  korunur; davranış beklentisi bozulmaz.
- `EmbeddingModel`, `BaseModel`'in yerine geçer; `IdentificationAgent`
  `BaseModel` tipini kullanır, `EmbeddingModel`'i doğrudan referans etmez.

### I — Interface Segregation Principle (Arayüz Ayrımı)

Ajanlar yalnızca ihtiyaç duydukları arayüzü uygular:

- `BaseAgent` yalnızca `run()` ve `receive_message()` metodlarını zorunlu kılar.
- Ajanlar gereksiz metodları miras almak zorunda değildir.
- `publish()`, `subscribe()`, `log_step()` gibi convenience metodlar
  `BaseAgent`'ta default implementasyon olarak sunulur; kullanım isteğe bağlıdır.

### D — Dependency Inversion Principle (Bağımlılık Tersine Çevirme)

Üst seviye modüller alt seviye detaylara bağımlı değildir:

- `Orchestrator`, somut ajan sınıflarına değil `BaseAgent` soyutlamasına bağımlıdır.
- Tüm ajanlar `MessageBus` soyutlamasına bağımlıdır; birbirini doğrudan çağırmaz.
- `IdentificationAgent`, `EmbeddingModel` ve `TripletLoss`'u constructor'dan
  alır; test ortamında farklı implementasyonlar inject edilebilir.
- `EvaluatorAgent`, `test_loader` ve `train_loader`'ı dışarıdan alır;
  veri hazırlama altyapısını bilmez.

---

## Clean Code Kararları

- **Magic number yok**: Tüm sabitler `core/config.py`'da tanımlanmıştır.
  `IMAGE_SIZE`, `EMBEDDING_DIM`, `BATCH_SIZE`, `EPOCHS`, `TRIPLET_MARGIN`,
  `UNKNOWN_THRESHOLD` vb. tek bir yerden yönetilir.
- **Tek sorumluluk — fonksiyon düzeyinde**: Her private metod (~20 satır)
  yalnızca tek iş yapar. Uzun metodlar `_train_loop / _train_one_epoch /
  _validate` gibi anlamlı parçalara bölünmüştür.
- **Anlamlı isimler**: `_predict_knn`, `_find_threshold_accuracy`,
  `_build_id_map` gibi isimler docstring okunmadan anlaşılır.
- **Docstring zorunluluğu**: Her modül, sınıf ve public/private metod
  docstring içerir; kodun ne yaptığı değil neden yapıldığı açıklanır.
- **Türkçe yorumlar, İngilizce kod**: Kod tabanı İngilizce isimlendirme
  kullanırken yorumlar Türkçe yazılmıştır. SOLID kararları `# SRP:`, `# OCP:`,
  `# DIP:` önekleriyle işaretlenmiştir.

---

## Çoklu Ajan Mimarisi

`MessageBus` pub/sub yapısı sayesinde ajanlar birbirini tanımaz:

```
DataCollectorAgent
    → Topics.DATA_COLLECTED
        PreprocessorAgent (dinler)
        ReportAgent       (dinler)

PreprocessorAgent
    → Topics.DATA_PREPROCESSED
        IdentificationAgent (dinler)
        ReportAgent         (dinler)

IdentificationAgent
    → Topics.MODEL_TRAINED
        EvaluatorAgent (dinler)
        ReportAgent    (dinler)

EvaluatorAgent
    → Topics.EVALUATION_DONE
        ReportAgent (dinler)
```

Bu mimari sayesinde:
- Bir ajanı değiştirmek diğer ajanların kodunu etkilemez.
- Yeni bir ajan eklemek yalnızca istenen topic'e `subscribe()` çağrısı gerektirir.
- Test ortamında her ajan bağımsız olarak izole edilebilir.

---

## Model Seçimi Gerekçesi

- **EfficientNet-B0**: Parametre/doğruluk dengesi iyi, küçük veri setlerinde
  transfer learning ile hızlı yakınsama sağlar.
- **Triplet Loss**: Contrastive Loss'a kıyasla daha kararlı embedding uzayı
  üretir; negatif örnekleme stratejisi (hard negative mining) ile genişletilebilir.
- **1-NN Sınıflandırma**: Az örnekli (50 birey × 6 görsel) yapıda
  parametresiz, cross-validation gerektirmeyen güçlü baseline.
- **L2 Normalizasyon**: Embedding vektörlerini birim küre üzerine oturtur;
  Euclidean mesafe ve cosine similarity monoton ilişkili hale gelir.
"""
