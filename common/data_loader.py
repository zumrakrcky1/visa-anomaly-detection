"""Ortak dönüşüm (transform) ve DataLoader hazırlama fonksiyonları."""

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms

from config.config import (
    BATCH_SIZE,
    DATASET_ROOT,
    IMAGE_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from .dataset import (
    VisAEvalDataset,
    VisAReconstructionDataset,
    build_test_samples,
    get_normal_images,
    split_normal_images,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(
    image_size: int = IMAGE_SIZE,
    normalize_imagenet: bool = False,
    augment_train: bool = True,
):
    """Yöntem ihtiyacına göre train, eval ve mask transformlarını döndürür.

    - Autoencoder için normalize_imagenet=False ([0, 1] aralığı).
    - PaDiM / PatchCore gibi pretrained backbone kullanan yöntemler için
      normalize_imagenet=True kullanılabilir.
    """
    train_ops = [transforms.Resize((image_size, image_size))]
    if augment_train:
        train_ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
        ])
    train_ops.append(transforms.ToTensor())

    eval_ops = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]

    if normalize_imagenet:
        norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        train_ops.append(norm)
        eval_ops.append(norm)

    mask_ops = transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.NEAREST,
        ),
        transforms.PILToTensor(),
    ])

    return transforms.Compose(train_ops), transforms.Compose(eval_ops), mask_ops


def prepare_category_dataloaders(
    category: str,
    batch_size: int = BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    normalize_imagenet: bool = False,
    augment_train: bool = True,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
    dataset_root: Path = DATASET_ROOT,
) -> dict:
    """Seçilen kategori için train / val / test DataLoader sözlüğü döndürür."""
    normal_paths = get_normal_images(category, dataset_root=dataset_root)
    train_paths, val_paths, test_normal_paths = split_normal_images(
        normal_paths,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    test_samples = build_test_samples(
        category,
        test_normal_paths=test_normal_paths,
        dataset_root=dataset_root,
    )

    train_tf, eval_tf, mask_tf = get_transforms(
        image_size=image_size,
        normalize_imagenet=normalize_imagenet,
        augment_train=augment_train,
    )

    train_ds = VisAReconstructionDataset(train_paths, transform=train_tf)
    val_ds = VisAReconstructionDataset(val_paths, transform=eval_tf)
    test_ds = VisAEvalDataset(
        test_samples,
        image_transform=eval_tf,
        mask_transform=mask_tf,
        image_size=image_size,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "counts": {
            "total_normal": len(normal_paths),
            "train": len(train_ds),
            "val": len(val_ds),
            "test_normal": len(test_normal_paths),
            "test_anomaly": len(test_ds) - len(test_normal_paths),
            "test_total": len(test_ds),
        },
    }
