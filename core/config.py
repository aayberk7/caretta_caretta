"""
config.py — Merkezi Yapılandırma Modülü

# Clean Code: Magic number kullanımını önlemek için tüm sabitler burada.
# Tek bir yerde değiştirilen bir sabit tüm sistemi etkiler; dağınık literal'lar hataları gizler.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Proje kök dizini (bu dosyanın konumuna göre hesaplanır)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Veri yolları
# ---------------------------------------------------------------------------
# Ham veri — images/ ve annotations.csv proje kökünde
# (archive/ alt klasörü yoksa doğrudan PROJECT_ROOT kullan)
RAW_DATA_PATH       = PROJECT_ROOT          # annotations.csv ve images/ buradadır
RAW_IMAGES_PATH     = PROJECT_ROOT / "images"
RAW_ANNOTATIONS_CSV = PROJECT_ROOT / "annotations.csv"

# İşlenmiş / çalışma dizinleri
DATA_PATH           = PROJECT_ROOT / "data"
IMAGES_PATH         = DATA_PATH / "images"
ANNOTATIONS_CSV     = DATA_PATH / "annotations.csv"

# Çıktı dizinleri
REPORTS_PATH        = PROJECT_ROOT / "reports"
CHECKPOINTS_PATH    = PROJECT_ROOT / "checkpoints"

# ---------------------------------------------------------------------------
# Görüntü parametreleri
# ---------------------------------------------------------------------------
IMAGE_SIZE          = (224, 224)   # EfficientNet-B0 beklenen giriş boyutu (H, W)
IMAGE_MEAN          = (0.485, 0.456, 0.406)   # ImageNet normalize ortalaması
IMAGE_STD           = (0.229, 0.224, 0.225)   # ImageNet normalize std sapması

# ---------------------------------------------------------------------------
# Model parametreleri
# ---------------------------------------------------------------------------
EMBEDDING_DIM       = 128          # Siamese network çıktı vektör boyutu
BACKBONE_NAME       = "efficientnet_b0"  # torchvision model anahtarı

# ---------------------------------------------------------------------------
# Eğitim hiper-parametreleri
# ---------------------------------------------------------------------------
BATCH_SIZE          = 16           # GPU belleğine göre ayarlanabilir
EPOCHS              = 30           # Maksimum eğitim epoch sayısı
LEARNING_RATE       = 1e-3         # Adam optimizer başlangıç öğrenme hızı
WEIGHT_DECAY        = 1e-5         # L2 regularizasyon katsayısı
LR_STEP_SIZE        = 10           # StepLR: kaç epoch'ta bir düşsün
LR_GAMMA            = 0.5          # StepLR: her adımda lr * gamma
EARLY_STOPPING_PATIENCE = 10        # Val loss iyileşmezse kaç epoch beklensin

# ---------------------------------------------------------------------------
# Değerlendirme parametreleri (EvaluatorAgent)
# ---------------------------------------------------------------------------
KNN_NEIGHBORS       = 1            # 1-NN: az veriyle parametresiz, güçlü baseline
UNKNOWN_THRESHOLD   = 1.0          # 1-NN mesafesi bu değeri geçerse "yeni birey"

# ---------------------------------------------------------------------------
# Loss parametreleri
# ---------------------------------------------------------------------------
CONTRASTIVE_MARGIN  = 1.0          # Contrastive Loss margin değeri
TRIPLET_MARGIN      = 0.3          # Triplet Loss margin değeri
LOSS_TYPE           = "triplet"    # "contrastive" | "triplet"

# ---------------------------------------------------------------------------
# Dataset bölümleme
# ---------------------------------------------------------------------------
TRAIN_RATIO         = 0.70         # Eğitim oranı (birey bazında)
VAL_RATIO           = 0.15         # Doğrulama oranı
TEST_RATIO          = 0.15         # Test oranı

RANDOM_SEED         = 42           # Tekrar üretilebilirlik için sabit seed

# ---------------------------------------------------------------------------
# Data augmentation parametreleri
# ---------------------------------------------------------------------------
AUG_ROTATION_DEGREES = 15          # ±15 derece rotasyon
AUG_BRIGHTNESS       = 0.3         # ColorJitter brightness faktörü
AUG_CONTRAST         = 0.3         # ColorJitter contrast faktörü
AUG_HFLIP_PROB       = 0.5         # Yatay çevirme olasılığı

# ---------------------------------------------------------------------------
# Dataset meta-bilgisi
# ---------------------------------------------------------------------------
NUM_TURTLES         = 50           # Toplam birey sayısı (01–50)
IMAGES_PER_TURTLE   = 6            # Her bireyin görüntü sayısı
ANGLES              = ("left", "right", "top")   # Kamera açısı etiketleri
ANNOTATION_LABEL    = "Head"       # CSV'deki bounding box label adı

# ---------------------------------------------------------------------------
# Dosya adı parse parametreleri
# ---------------------------------------------------------------------------
FILENAME_SEP        = "_"          # turtle_id_year_angle_name.JPG ayracı
TURTLE_ID_INDEX     = 0            # Dosya adında turtle_id'nin konumu
YEAR_INDEX          = 1            # Dosya adında year'ın konumu
ANGLE_INDEX         = 2            # Dosya adında angle'ın konumu

# ---------------------------------------------------------------------------
# Loglama
# ---------------------------------------------------------------------------
LOG_LEVEL           = "INFO"       # Python logging seviyesi
PROCESS_LOG_FILE    = "process_log.txt"
TRAINING_LOG_FILE   = "training_report.txt"
EVALUATION_LOG_FILE = "evaluation_report.txt"
DESIGN_DOC_FILE     = "design_decisions.md"
