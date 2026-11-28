"""Ortak yardımcı fonksiyonlar: seed sabitleme, cihaz seçimi ve klasör yönetimi."""

import random
from pathlib import Path
import numpy as np
import torch

from config.config import CHECKPOINTS_DIR, RESULTS_DIR, SEED


def set_seed(seed: int = SEED) -> None:
    """Tekrarlanabilir sonuçlar için Python, NumPy ve PyTorch seed'lerini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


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


def get_method_dirs(method_name: str) -> tuple[Path, Path]:
    """Bir yöntem için (checkpoint_dir, result_dir) klasörlerini oluşturup döndürür."""
    ckpt_dir = ensure_dir(CHECKPOINTS_DIR / method_name)
    res_dir = ensure_dir(RESULTS_DIR / method_name)
    return ckpt_dir, res_dir
