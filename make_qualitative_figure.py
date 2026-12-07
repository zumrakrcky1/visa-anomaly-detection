"""Aynı test görüntülerinde üç yöntemin anomali haritalarını yan yana gösteren nitel karşılaştırma.

Kullanım (üç yöntemin checkpoint'leri hazırken):
    python -m make_qualitative_figure

Her yöntemin haritası kendi ölçeğinde olduğundan (yeniden yapılandırma hatası, Mahalanobis,
en yakın komşu uzaklığı) doğrudan karşılaştırılamaz. Bu yüzden her harita, o yöntemin
validation normal görüntülerinden bulunan değerlerle ölçeklenir:
    0 = normal piksellerin medyanı, 1 = Dice/IoU için kullanılan eşik (%99 yüzdelik).
Beyaz kontur eşiği geçen bölgeyi (tahmin edilen maske), yeşil kontur gerçek maskeyi gösterir.

Çıktı: results/comparison/<SPLIT_MODE>/qualitative_<kategori>.png
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from config.config import AE_MAIN_VARIANT, CATEGORIES, IMAGE_SIZE, PIN_MEMORY, RESULTS_DIR, SPLIT_MODE
from common.data_loader import prepare_category_dataloaders
from common.metrics import threshold_from_normal_maps
from common.utils import ensure_dir, get_device, get_method_dirs, set_seed
from methods.autoencoder.anomaly_map import compute_feature_anomaly_map
from methods.autoencoder.model import FeatureAutoencoder, ResNetFeatureExtractor
from methods.autoencoder.test import V4_DEFAULT_PARAMS
from methods.padim.anomaly_map import compute_padim_anomaly_maps
from methods.padim.model import PaDiMModel
from methods.patchcore.anomaly_map import compute_patchcore_anomaly_maps
from methods.patchcore.model import PatchCoreModel

NUM_SAMPLES = 3
DISPLAY_MAX = 2.0  # eşiğin 2 katı ve üstü aynı (en sıcak) renkte gösterilir


def _ae_scorer(category: str, device: torch.device):
    ckpt_dir, _ = get_method_dirs("autoencoder")
    extractor = ResNetFeatureExtractor(out_size=(64, 64)).to(device)
    model = FeatureAutoencoder(in_channels=extractor.out_channels, latent_channels=64)
    model.load_state_dict(torch.load(ckpt_dir / f"{category}_feat_autoencoder.pth", map_location=device, weights_only=True))
    model = model.to(device).eval()

    @torch.no_grad()
    def score(images: torch.Tensor) -> np.ndarray:
        f_in = extractor(images.to(device, non_blocking=PIN_MEMORY))
        f_rec = model(f_in)
        return np.stack([
            compute_feature_anomaly_map(
                f_in[j:j + 1], f_rec[j:j + 1], target_size=(IMAGE_SIZE, IMAGE_SIZE),
                blur_sigma=V4_DEFAULT_PARAMS["blur_sigma"], metric=V4_DEFAULT_PARAMS["metric"],
                top_percent=V4_DEFAULT_PARAMS["top_percent"],
            )[0]
            for j in range(f_in.size(0))
        ])
    return score, False


def _padim_scorer(category: str, device: torch.device):
    ckpt_dir, _ = get_method_dirs("padim")
    model = PaDiMModel().to(device)
    ckpt = torch.load(ckpt_dir / f"{category}_padim.pt", map_location=device, weights_only=True)
    mean, cov_inv = ckpt["mean"].to(device), ckpt["cov_inv"].to(device)

    def score(images: torch.Tensor) -> np.ndarray:
        return compute_padim_anomaly_maps(model(images.to(device)), mean, cov_inv, image_size=IMAGE_SIZE)[0]
    return score, True


def _patchcore_scorer(category: str, device: torch.device):
    ckpt_dir, _ = get_method_dirs("patchcore")
    model = PatchCoreModel().to(device)
    bank = torch.load(ckpt_dir / f"{category}_patchcore.pt", map_location="cpu", weights_only=True)["memory_bank"].to(device)

    def score(images: torch.Tensor) -> np.ndarray:
        return compute_patchcore_anomaly_maps(model(images.to(device)), bank, image_size=IMAGE_SIZE)[0]
    return score, True


METHODS = [
    (f"Autoencoder ({AE_MAIN_VARIANT})", _ae_scorer),
    ("PaDiM", _padim_scorer),
    ("PatchCore", _patchcore_scorer),
]


def _pick_samples(test_ds) -> list[int]:
    """Anomali görüntülerinden eşit aralıklı, sabit (seçici olmayan) örnekler."""
    anomaly_idx = [i for i, (_, label, _) in enumerate(test_ds.samples) if label == 1]
    positions = np.linspace(0, len(anomaly_idx) - 1, NUM_SAMPLES).round().astype(int)
    return [anomaly_idx[p] for p in positions]


def _scaled_maps(scorer, normalize: bool, category: str, sample_idx: list[int]) -> np.ndarray:
    loaders = prepare_category_dataloaders(category, normalize_imagenet=normalize, augment_train=False)
    val_maps = np.concatenate([scorer(images) for images, _ in loaders["val"]])
    base = float(np.median(val_maps))
    thr = threshold_from_normal_maps(val_maps)
    test_ds = loaders["test"].dataset
    images = torch.stack([test_ds[i]["image"] for i in sample_idx])
    maps = scorer(images)
    return (maps - base) / max(thr - base, 1e-8)


def make_figure(category: str, device: torch.device) -> None:
    raw = prepare_category_dataloaders(category, normalize_imagenet=False, augment_train=False)["test"].dataset
    sample_idx = _pick_samples(raw)

    method_maps = []
    for _, factory in METHODS:
        scorer, normalize = factory(category, device)
        method_maps.append(_scaled_maps(scorer, normalize, category, sample_idx))
        del scorer
        torch.cuda.empty_cache()

    cols = 2 + len(METHODS)
    fig, axes = plt.subplots(len(sample_idx), cols, figsize=(3.2 * cols, 3.2 * len(sample_idx)))
    for r, idx in enumerate(sample_idx):
        item = raw[idx]
        img = item["image"].permute(1, 2, 0).numpy()
        gt = item["mask"][0].numpy()
        axes[r, 0].imshow(img)
        axes[r, 1].imshow(gt, cmap="gray")
        for c, maps in enumerate(method_maps):
            ax = axes[r, 2 + c]
            ax.imshow(img)
            ax.imshow(np.clip(maps[r], 0, DISPLAY_MAX), cmap="jet", alpha=0.5, vmin=0, vmax=DISPLAY_MAX)
            ax.contour(maps[r] >= 1.0, levels=[0.5], colors="white", linewidths=1.0)
            ax.contour(gt, levels=[0.5], colors="lime", linewidths=1.0)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    for c, title in enumerate(["Görüntü", "Gerçek maske", *[m[0] for m in METHODS]]):
        axes[0, c].set_title(title, fontsize=11)
    fig.suptitle(f"{category} — beyaz: eşiği geçen bölge, yeşil: gerçek maske", fontsize=12)
    fig.tight_layout()

    out_dir = ensure_dir(RESULTS_DIR / "comparison" / SPLIT_MODE)
    path = out_dir / f"qualitative_{category}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Kaydedildi: {path}")


def main() -> None:
    set_seed()
    device = get_device()
    for category in CATEGORIES:
        make_figure(category, device)


if __name__ == "__main__":
    main()
