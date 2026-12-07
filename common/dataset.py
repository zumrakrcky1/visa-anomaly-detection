"""VisA veri seti dosya keşfi, train/val/test bölme ve Dataset sınıfları."""

import csv
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from config.config import (
    DATASET_ROOT,
    OFFICIAL_SPLIT_CSV,
    SEED,
    SPLIT_MODE,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def get_normal_images(category: str, dataset_root: Path = DATASET_ROOT) -> list[str]:
    """Seçilen kategorideki tüm normal görüntü yollarını sıralı döndürür."""
    normal_dir = Path(dataset_root) / category / "Data" / "Images" / "Normal"
    if not normal_dir.exists():
        raise FileNotFoundError(f"Normal görüntü klasörü bulunamadı: {normal_dir}")
    return sorted(
        str(p) for p in normal_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_anomaly_images(category: str, dataset_root: Path = DATASET_ROOT) -> list[str]:
    """Seçilen kategorideki tüm anomalili görüntü yollarını sıralı döndürür."""
    anomaly_dir = Path(dataset_root) / category / "Data" / "Images" / "Anomaly"
    if not anomaly_dir.exists():
        raise FileNotFoundError(f"Anomali görüntü klasörü bulunamadı: {anomaly_dir}")
    return sorted(
        str(p) for p in anomaly_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_ground_truth_mask(
    image_path: str | Path,
    category: str,
    dataset_root: Path = DATASET_ROOT,
) -> Optional[str]:
    """Bir anomali görüntüsüne karşılık gelen ground-truth maske yolunu bulur."""
    mask_dir = Path(dataset_root) / category / "Data" / "Masks" / "Anomaly"
    if not mask_dir.exists():
        return None

    # Yalnızca birebir dosya adı eşleşmesi kabul edilir. (Eski alt-dize eşleşmesi "01" görüntüsüne
    # "010" maskesini verebiliyordu; eşleşme yoksa maske boş sayılır ve uyarı verilir.)
    image_stem = Path(image_path).stem
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        candidate = mask_dir / f"{image_stem}{ext}"
        if candidate.exists():
            return str(candidate)

    print(f"[UYARI] Maske bulunamadı: {image_path}")
    return None


def split_normal_images(
    image_paths: list[str],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> tuple[list[str], list[str], list[str]]:
    """Normal görüntüleri sabit seed ile train / validation / test olarak böler."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(f"Bölme oranları toplamı 1.0 olmalı, mevcut: {total_ratio:.3f}")

    shuffled = list(image_paths)
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_paths = shuffled[:train_end]
    val_paths = shuffled[train_end:val_end]
    test_normal_paths = shuffled[val_end:]
    return train_paths, val_paths, test_normal_paths


def build_test_samples(
    category: str,
    test_normal_paths: list[str],
    dataset_root: Path = DATASET_ROOT,
) -> list[tuple[str, int, Optional[str]]]:
    """Test seti için (image_path, label, mask_path) listesi oluşturur (0=Normal, 1=Anomaly)."""
    samples: list[tuple[str, int, Optional[str]]] = [
        (p, 0, None) for p in test_normal_paths
    ]
    for anom_path in get_anomaly_images(category, dataset_root=dataset_root):
        mask_path = find_ground_truth_mask(anom_path, category, dataset_root=dataset_root)
        samples.append((anom_path, 1, mask_path))
    return samples


def load_official_split(
    category: str,
    dataset_root: Path = DATASET_ROOT,
    csv_path: Path = OFFICIAL_SPLIT_CSV,
) -> tuple[list[str], list[tuple[str, int, Optional[str]]]]:
    """VisA resmî 1-sınıf bölmesini (1cls.csv) okur.

    Returns:
        train_normal_paths: resmî train bölümündeki normal görüntüler (sıralı).
        test_samples: resmî test bölümü için (image_path, label, mask_path) listesi.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Resmî bölme dosyası bulunamadı: {csv_path}")

    root = Path(dataset_root)
    train_paths: list[str] = []
    test_samples: list[tuple[str, int, Optional[str]]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["object"] != category:
                continue
            image_path = str(root / row["image"])
            if row["split"] == "train":
                if row["label"] != "normal":
                    raise ValueError(f"Resmî train bölümünde anomali beklenmiyordu: {row}")
                train_paths.append(image_path)
            elif row["split"] == "test":
                is_anomaly = row["label"] == "anomaly"
                mask_path = str(root / row["mask"]) if is_anomaly and row["mask"] else None
                test_samples.append((image_path, int(is_anomaly), mask_path))

    if not train_paths or not test_samples:
        raise ValueError(f"'{category}' kategorisi resmî bölmede bulunamadı: {csv_path}")
    # Normaller önce gelsin (custom bölmeyle aynı sıra), her grup kendi içinde sıralı.
    test_samples.sort(key=lambda s: (s[1], s[0]))
    return sorted(train_paths), test_samples


def get_category_split(
    category: str,
    split_mode: str = SPLIT_MODE,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
    dataset_root: Path = DATASET_ROOT,
) -> tuple[list[str], list[str], list[tuple[str, int, Optional[str]]]]:
    """Tüm yöntemlerin kullandığı tek bölme noktası: (train_paths, val_paths, test_samples).

    - "official": resmî test aynen kullanılır; resmî train normallerinin val_ratio kadarı
      sabit seed ile validation'a ayrılır (early stopping ve eşik seçimi için).
    - "custom": normaller TRAIN/VAL/TEST_RATIO ile bölünür, tüm anomaliler teste girer.
    Validation yalnızca normal görüntü içerir; test bilgisi hiçbir ayarda kullanılmaz.
    """
    if split_mode == "official":
        official_train, test_samples = load_official_split(category, dataset_root=dataset_root)
        shuffled = list(official_train)
        random.Random(seed).shuffle(shuffled)
        n_val = int(round(len(shuffled) * val_ratio))
        return sorted(shuffled[n_val:]), sorted(shuffled[:n_val]), test_samples

    if split_mode == "custom":
        normal_paths = get_normal_images(category, dataset_root=dataset_root)
        train_paths, val_paths, test_normal_paths = split_normal_images(normal_paths, seed=seed)
        test_samples = build_test_samples(category, test_normal_paths, dataset_root=dataset_root)
        return train_paths, val_paths, test_samples

    raise ValueError(f"Bilinmeyen SPLIT_MODE: {split_mode!r} ('official' veya 'custom' olmalı)")


class VisAReconstructionDataset(Dataset):
    """Normal görüntülerle Autoencoder/özellik çıkarımı eğitimi için Dataset (input, target)."""

    def __init__(self, image_paths: list[str], transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, image


class VisAEvalDataset(Dataset):
    """Test ve anomali haritası değerlendirmesi için ortak Dataset (tüm yöntemler)."""

    def __init__(
        self,
        samples: list[tuple[str, int, Optional[str]]],
        image_transform=None,
        mask_transform=None,
        image_size: int = 256,
    ):
        self.samples = samples
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        image_path, label, mask_path = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        if self.image_transform is not None:
            image = self.image_transform(image)

        if mask_path is not None and os.path.exists(mask_path):
            mask_img = Image.open(mask_path).convert("L")
            if self.mask_transform is not None:
                # VisA maskeleri 0/1 veya 0/255 olabildiği için > 0 ile kesin binary yap
                mask = (self.mask_transform(mask_img) > 0).float()
            else:
                mask_img = mask_img.resize((self.image_size, self.image_size), Image.NEAREST)
                mask = torch.from_numpy((np.array(mask_img) > 0).astype(np.float32)).unsqueeze(0)
        else:
            mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)

        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "mask": mask,
            "path": image_path,
        }
