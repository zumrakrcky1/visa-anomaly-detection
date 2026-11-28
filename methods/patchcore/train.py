"""PatchCore eğitim (memory bank oluşturma) şablonu.

Kullanım:
    python -m methods.patchcore.train
"""

from config.config import CATEGORIES
from common.data_loader import prepare_category_dataloaders
from common.utils import get_device, get_method_dirs, set_seed


def main() -> None:
    set_seed()
    _ = get_device()
    ckpt_dir, _ = get_method_dirs("patchcore")

    for category in CATEGORIES:
        # PatchCore pretrained ImageNet backbone kullandığı için normalize_imagenet=True önerilir
        loaders = prepare_category_dataloaders(
            category,
            normalize_imagenet=True,
            augment_train=False,
        )
        print(f"[PatchCore] {category} hazır -> {loaders['counts']} | checkpoint klasörü: {ckpt_dir}")
        # TODO: Normal görüntülerden patch feature'ları çıkarılıp coreset memory bank kaydedilecek.


if __name__ == "__main__":
    main()
