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

# Normal görüntülerin Train / Validation / Test bölme oranları (toplam = 1.0)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Autoencoder eğitim hiperparametreleri
NUM_EPOCHS = 100
PATIENCE = 15
LEARNING_RATE = 0.0003
