"""PaDiM "eğitimi": normal görüntülerden konum başına Gauss dağılımı (mean, cov_inv) kestirimi.

Kullanım:
    python -m methods.padim.train

Not: Ağ ağırlıkları güncellenmez; yalnızca train bölümündeki normal görüntülerin
istatistikleri hesaplanır. Validation bölümü PaDiM'de kullanılmaz (erken durdurma yok).
"""

import time

import torch

from config.config import CATEGORIES, IMAGE_SIZE, PIN_MEMORY, SPLIT_MODE
from common.data_loader import prepare_category_dataloaders
from common.utils import get_device, get_method_dirs, set_seed
from methods.padim.model import BACKBONE_NAME, COV_EPS, GaussianEstimator, PaDiMModel


def fit_category(category: str, model: PaDiMModel, device: torch.device) -> dict:
    """Tek kategori için Gauss parametrelerini kestirir ve checkpoint olarak kaydeder."""
    ckpt_dir, _ = get_method_dirs("padim")
    loaders = prepare_category_dataloaders(
        category,
        normalize_imagenet=True,
        augment_train=False,
    )
    print(f"\n[PaDiM] {category} | {loaders['counts']}")

    t0 = time.time()
    estimator = None
    feat_hw = None
    for images, _ in loaders["train"]:
        embedding = model(images.to(device, non_blocking=PIN_MEMORY))
        if estimator is None:
            feat_hw = tuple(embedding.shape[-2:])
            estimator = GaussianEstimator(
                dim=embedding.shape[1],
                num_positions=feat_hw[0] * feat_hw[1],
                device=device,
            )
        estimator.update(embedding)

    mean, cov_inv = estimator.finalize(eps=COV_EPS)
    model_path = ckpt_dir / f"{category}_padim.pt"
    torch.save(
        {
            "mean": mean.cpu(),
            "cov_inv": cov_inv.cpu(),
            "feature_idx": model.feature_idx.cpu(),
            "feature_hw": feat_hw,
            "image_size": IMAGE_SIZE,
            "backbone": BACKBONE_NAME,
            "num_train_images": estimator.n,
            "split": SPLIT_MODE,
        },
        model_path,
    )
    print(
        f"[PaDiM] {category} tamamlandı: {estimator.n} görüntü, "
        f"özellik haritası {feat_hw}, boyut {mean.shape[1]} | "
        f"{time.time() - t0:.1f}s | Kayıt: {model_path}"
    )
    return {"category": category, "path": model_path}


def main() -> None:
    set_seed()
    device = get_device()
    model = PaDiMModel().to(device)
    for category in CATEGORIES:
        fit_category(category, model, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
