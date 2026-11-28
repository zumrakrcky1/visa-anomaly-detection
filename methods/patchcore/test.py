"""PatchCore test ve ortak metrik değerlendirme şablonu.

Kullanım:
    python -m methods.patchcore.test
"""

from config.config import CATEGORIES
from common.data_loader import prepare_category_dataloaders
from common.utils import get_device, get_method_dirs, set_seed


def main() -> None:
    set_seed()
    _ = get_device()
    ckpt_dir, res_dir = get_method_dirs("patchcore")

    for category in CATEGORIES:
        loaders = prepare_category_dataloaders(
            category,
            normalize_imagenet=True,
            augment_train=False,
        )
        print(
            f"[PatchCore Test] {category} test örnekleri: {loaders['counts']['test_total']} | "
            f"ckpt: {ckpt_dir} | results: {res_dir}"
        )
        # TODO: Nearest-neighbor mesafeleriyle anomaly_map üretip common.metrics.evaluate_anomaly_detection çağırın.


if __name__ == "__main__":
    main()
