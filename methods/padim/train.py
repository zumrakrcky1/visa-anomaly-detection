"""PaDiM eğitim (normal görüntü dağılımı: ortalama ve kovaryans hesaplama) şablonu.

Kullanım:
    python -m methods.padim.train
"""

from config.config import CATEGORIES
from common.data_loader import prepare_category_dataloaders
from common.utils import get_device, get_method_dirs, set_seed


def main() -> None:
    set_seed()
    device = get_device()
    ckpt_dir, _ = get_method_dirs("padim")

    for category in CATEGORIES:
        # PaDiM pretrained ImageNet backbone kullandığı için normalize_imagenet=True önerilir
        loaders = prepare_category_dataloaders(
            category,
            normalize_imagenet=True,
            augment_train=False,
        )
        print(f"[PaDiM] {category} hazır -> {loaders['counts']} | checkpoint klasörü: {ckpt_dir}")
        # TODO: Normal train görüntüleri üzerinden Gauss dağılımı (mean, cov_inv) hesaplanıp kaydedilecek.


if __name__ == "__main__":
    main()
