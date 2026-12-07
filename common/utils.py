"""Ortak yardımcı fonksiyonlar: seed sabitleme, cihaz seçimi ve klasör yönetimi."""

import random
from pathlib import Path
import numpy as np
import torch

from config.config import CHECKPOINTS_DIR, RESULTS_DIR, SEED, SPLIT_MODE


def set_seed(seed: int = SEED) -> None:
    """Tekrarlanabilir sonuçlar için Python, NumPy ve PyTorch seed'lerini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # benchmark=True her çalıştırmada farklı konvolüsyon algoritması seçebildiği için
    # sonuçları tekrarlanamaz kılıyordu; deterministik mod tercih edilir.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(verbose: bool = True) -> torch.device:
    """CUDA destekli GPU varsa cuda, yoksa cpu döndürür."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        print(f"Device: {device} ({gpu_name})")
    return device


def ensure_dir(path: str | Path) -> Path:
    """Klasör yoksa oluşturur ve Path nesnesi döndürür."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_method_dirs(method_name: str, split_mode: str = SPLIT_MODE) -> tuple[Path, Path]:
    """Bir yöntem için (checkpoint_dir, result_dir) klasörlerini oluşturup döndürür.

    Klasörler bölme moduna göre ayrılır (ör. checkpoints/padim/official/). Böylece bir bölmeyle
    eğitilmiş model, eğitim görüntülerini içerebilen diğer bölmenin testinde yanlışlıkla
    kullanılamaz.
    """
    ckpt_dir = ensure_dir(CHECKPOINTS_DIR / method_name / split_mode)
    res_dir = ensure_dir(RESULTS_DIR / method_name / split_mode)
    return ckpt_dir, res_dir
