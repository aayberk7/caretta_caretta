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
