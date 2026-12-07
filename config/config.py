"""Ortak proje konfigürasyonu (yollar, hiperparametreler, veri bölme oranları)."""

import os
from pathlib import Path
import torch

# Proje kök dizini (.../derin_ö_proje)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_dataset_root() -> Path:
    """Önce data/VisA, yoksa proje kökündeki VisA klasörünü kullan."""
    data_visa = PROJECT_ROOT / "data" / "VisA"
    root_visa = PROJECT_ROOT / "VisA"
    if data_visa.exists():
        return data_visa
    return root_visa


DATASET_ROOT = _resolve_dataset_root()
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

# Aktif çalışılan VisA kategorileri
CATEGORIES = ["capsules", "pipe_fryum", "pcb1"]

# VisA veri setindeki tüm kategoriler
ALL_VISA_CATEGORIES = [
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
]

# Görüntü ve DataLoader ayarları
IMAGE_SIZE = 256
BATCH_SIZE = 32
SEED = 42

# Windows ortamında multiprocessing kaynaklı takılmaları önlemek için 0 kullanılır
NUM_WORKERS = 0 if os.name == "nt" else 2
PIN_MEMORY = torch.cuda.is_available()

# Veri bölme modu:
#   "official": VisA'nın resmî 1-sınıf bölmesi (split_csv/1cls.csv). Literatürle karşılaştırılabilir.
#               Test seti resmî testtir; resmî train normallerinin VAL_RATIO kadarı validation'a ayrılır.
#   "custom"  : Eski bölme. Tüm normaller TRAIN/VAL/TEST_RATIO ile bölünür, tüm anomaliler teste girer.
SPLIT_MODE = "official"
OFFICIAL_SPLIT_CSV = DATASET_ROOT / "split_csv" / "1cls.csv"

# "custom" modunda normal görüntülerin Train / Validation / Test oranları (toplam = 1.0).
# "official" modunda yalnızca VAL_RATIO kullanılır (resmî train içinden validation payı).
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Segmentasyon (Dice/IoU) eşiği test maskelerine bakılmadan, validation setindeki NORMAL
# görüntülerin piksel skorlarının bu yüzdeliğinden seçilir (normallerde ~%1 yanlış pozitif).
PIXEL_THRESHOLD_QUANTILE = 0.99

# AUPRO, yanlış pozitif oranı bu sınıra kadar integre edilir (MVTec/VisA standardı: 0.3).
AUPRO_FPR_LIMIT = 0.3

# Autoencoder eğitim hiperparametreleri
# 4 GB GPU'da batch 32 (V3: ~3.4 GB) belleği taşırıp Windows sürücüsünün sistem RAM'ine
# taşmasına (sysmem fallback, ~10x yavaşlama) yol açıyordu; 16 hem sığar hem görüntü başına daha hızlıdır.
AE_BATCH_SIZE = 16
NUM_EPOCHS = 100
PATIENCE = 15
LEARNING_RATE = 0.0003

# Ana karşılaştırma tablosunda Autoencoder'ı temsil eden varyant. Test sonucuna bakılarak
# seçilmemesi için burada önceden sabitlenir (ablasyon tablosu tüm varyantları ayrıca gösterir).
AE_MAIN_VARIANT = "V4_FeatureAE"

# PatchCore: memory bank'ten açgözlü (greedy k-center) coreset ile tutulacak patch oranı.
# Makale %1 / %10 / %25 raporlar; %10 doğruluk-hız dengesi için yaygın varsayılandır.
PATCHCORE_CORESET_RATIO = 0.10
