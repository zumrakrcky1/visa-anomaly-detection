"""Autoencoder değerlendirme ve V1 / V2 / V3 / V4 / V5 ablasyon karşılaştırması.

Kullanım:
    python -m methods.autoencoder.test

Adillik kuralları:
    - Dice/IoU eşiği yalnızca validation NORMAL görüntülerinin haritalarından seçilir.
    - Ana tablo (metrics.csv) için varyant config.AE_MAIN_VARIANT ile önceden sabitlenmiştir;
      en yüksek test skoruna göre seçilmez.
    - "V4_FeatureAE_tuned_oracle" harita ayarları test sonuçlarına bakılarak bulunduğu için
      yalnızca üst sınır (oracle) olarak raporlanır, ana karşılaştırmaya girmez.
"""

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from config.config import AE_MAIN_VARIANT, CATEGORIES, IMAGE_SIZE, PIN_MEMORY, SPLIT_MODE
from common.data_loader import prepare_category_dataloaders
from common.metrics import evaluate_anomaly_detection, save_metrics_csv
from common.utils import get_device, get_method_dirs, set_seed
from common.visualization import plot_anomaly_sample, plot_method_comparison
from methods.autoencoder.anomaly_map import compute_feature_anomaly_map, compute_reconstruction_residual
from methods.autoencoder.model import ConvAutoencoder, FeatureAutoencoder, ResNetFeatureExtractor, ResUpsampleAutoencoder


# Aşama 7b'de TEST sonuçlarına bakılarak bulunan kategoriye özel V4 harita ayarları (oracle).
V4_TUNED_PARAMS = {
    "capsules":   {"metric": "l2_cosine", "blur_sigma": 1.0, "top_percent": 1.0},
    "pipe_fryum": {"metric": "cosine",    "blur_sigma": 4.0, "top_percent": 0.2},
    "pcb1":       {"metric": "l2_cosine", "blur_sigma": 2.5, "top_percent": 0.5},
}
V4_DEFAULT_PARAMS = {"metric": "l2_cosine", "blur_sigma": 4.0, "top_percent": 1.0}

# Bir görüntü batch'inden (B,3,H,W) -> (haritalar, skorlar, yeniden yapılandırmalar | None)
ScoreFn = Callable[[torch.Tensor], tuple[list[np.ndarray], list[float], torch.Tensor | None]]


def _iter_batches(loader):
    """Test (dict) ve validation ((x, x) tuple) loader'larını ortak biçime çevirir."""
    for batch in loader:
        if isinstance(batch, dict):
            yield batch["image"], batch["label"].numpy(), batch["mask"][:, 0].numpy()
        else:
            images = batch[0]
            n = images.size(0)
            yield images, np.zeros(n, dtype=int), np.zeros((n, *images.shape[-2:]), dtype=np.float32)


def _run(loader, score_fn: ScoreFn, keep_images: bool) -> dict:
    """Bir loader üzerindeki tüm görüntüler için harita ve skor üretir."""
    out = {"maps": [], "scores": [], "labels": [], "masks": [], "inputs": [], "recons": []}
    with torch.no_grad():
        for images, labels, masks in _iter_batches(loader):
            maps, scores, recons = score_fn(images)
            out["maps"].extend(maps)
            out["scores"].extend(scores)
            out["labels"].append(labels)
            out["masks"].append(masks)
            if keep_images:
                out["inputs"].append(images)
                if recons is not None:
                    out["recons"].append(recons)
    out["maps"] = np.stack(out["maps"]).astype(np.float32)
    out["scores"] = np.asarray(out["scores"], dtype=float)
    out["labels"] = np.concatenate(out["labels"])
    out["masks"] = np.concatenate(out["masks"])
    out["inputs"] = torch.cat(out["inputs"]) if out["inputs"] else None
    out["recons"] = torch.cat(out["recons"]) if out["recons"] else None
    return out


def _pixel_score_fn(model: torch.nn.Module, device: torch.device, mode: str) -> ScoreFn:
    def fn(images: torch.Tensor):
        recs = model(images.to(device, non_blocking=PIN_MEMORY)).cpu()
        pairs = [compute_reconstruction_residual(images[i], recs[i], mode=mode) for i in range(images.size(0))]
        return [p[0] for p in pairs], [p[1] for p in pairs], recs
    return fn


def _perceptual_score_fn(model: torch.nn.Module, extractor: ResNetFeatureExtractor, device: torch.device) -> ScoreFn:
    """V3 yeniden yapılandırmasının ResNet18 özellik uzayındaki farkı."""
    def fn(images: torch.Tensor):
        x = images.to(device, non_blocking=PIN_MEMORY)
        recs = model(x)
        f_in, f_rec = extractor(x), extractor(recs)
        pairs = [
            compute_feature_anomaly_map(f_in[j:j + 1], f_rec[j:j + 1], target_size=(IMAGE_SIZE, IMAGE_SIZE), blur_sigma=4.0)
            for j in range(f_in.size(0))
        ]
        return [p[0] for p in pairs], [p[1] for p in pairs], recs.cpu()
    return fn


def _feature_score_fn(model: torch.nn.Module, extractor: ResNetFeatureExtractor, device: torch.device, params: dict) -> ScoreFn:
    def fn(images: torch.Tensor):
        f_in = extractor(images.to(device, non_blocking=PIN_MEMORY))
        f_rec = model(f_in)
        pairs = [
            compute_feature_anomaly_map(
                f_in[j:j + 1], f_rec[j:j + 1],
                target_size=(IMAGE_SIZE, IMAGE_SIZE),
                blur_sigma=params["blur_sigma"], metric=params["metric"], top_percent=params["top_percent"],
            )
            for j in range(f_in.size(0))
        ]
        return [p[0] for p in pairs], [p[1] for p in pairs], None
    return fn


def _save_visual_samples(variant: str, category: str, test_out: dict, res_dir: Path, num_vis: int = 2) -> None:
    saved = 0
    for i in np.where(test_out["labels"] == 1)[0]:
        recons = test_out["recons"]
        plot_anomaly_sample(
            original_rgb=test_out["inputs"][i].permute(1, 2, 0).numpy(),
            ground_truth=test_out["masks"][i],
            anomaly_map=test_out["maps"][i],
            reconstruction=recons[i].permute(1, 2, 0).numpy() if recons is not None else None,
            title=f"{variant} | {category.upper()} | Sample {saved + 1}",
            save_path=res_dir / f"{category}_{variant}_sample_{saved + 1}.png",
            show=False,
        )
        saved += 1
        if saved >= num_vis:
            break


def _evaluate_variant(
    tag: str,
    category: str,
    score_fn: ScoreFn,
    loaders: dict,
    res_dir: Path,
    save_samples: bool = True,
) -> dict:
    val_out = _run(loaders["val"], score_fn, keep_images=False)
    test_out = _run(loaders["test"], score_fn, keep_images=save_samples)
    metrics = evaluate_anomaly_detection(
        test_out["labels"], test_out["scores"], test_out["masks"], test_out["maps"], val_maps=val_out["maps"]
    )
    metrics.update({"method": tag, "category": category, "split": SPLIT_MODE})
    if save_samples:
        _save_visual_samples(tag, category, test_out, res_dir)
    print(
        f"  {tag:<28} Image AUROC {metrics['image_auroc']:.4f} | Pixel AUROC {metrics['pixel_auroc']:.4f} | "
        f"AUPRO {metrics['aupro']:.4f} | Dice {metrics['dice']:.4f}",
        flush=True,
    )
    return metrics


def _load(model: torch.nn.Module, path: Path, device: torch.device) -> torch.nn.Module:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def evaluate_all_versions() -> pd.DataFrame:
    set_seed()
    device = get_device()
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    extractor = ResNetFeatureExtractor(out_size=(64, 64)).to(device)

    all_records: list[dict] = []

    for category in CATEGORIES:
        print(f"\n=== {category} ({SPLIT_MODE} bölme) ===")
        loaders = prepare_category_dataloaders(category, normalize_imagenet=False, augment_train=False)

        # 1) V1 & V2: ConvAutoencoder (ham L1 / yumuşatılmış L1)
        v1_path = ckpt_dir / f"{category}_autoencoder.pth"
        if v1_path.exists():
            m_v1 = _load(ConvAutoencoder(), v1_path, device)
            for mode, tag in [("v1", "V1_ConvAE_raw"), ("v2_smooth", "V2_ConvAE_smooth")]:
                all_records.append(_evaluate_variant(
                    tag, category, _pixel_score_fn(m_v1, device, mode), loaders, res_dir, save_samples=(mode == "v2_smooth")
                ))

        # 2) V3: ResUpsampleAutoencoder (piksel farkı + ResNet perceptual farkı)
        v3_path = ckpt_dir / f"{category}_res_autoencoder.pth"
        if v3_path.exists():
            m_v3 = _load(ResUpsampleAutoencoder(latent_channels=48), v3_path, device)
            all_records.append(_evaluate_variant(
                "V3_ResAE_smooth", category, _pixel_score_fn(m_v3, device, "v2_smooth"), loaders, res_dir
            ))
            all_records.append(_evaluate_variant(
                "V3_ResAE_perceptual", category, _perceptual_score_fn(m_v3, extractor, device), loaders, res_dir, save_samples=False
            ))

        # 3) V4: FeatureAutoencoder (sabit ayar = ana varyant; test-ayarlı = oracle)
        v4_path = ckpt_dir / f"{category}_feat_autoencoder.pth"
        if v4_path.exists():
            m_v4 = _load(FeatureAutoencoder(in_channels=extractor.out_channels, latent_channels=64), v4_path, device)
            all_records.append(_evaluate_variant(
                "V4_FeatureAE", category, _feature_score_fn(m_v4, extractor, device, V4_DEFAULT_PARAMS), loaders, res_dir
            ))
            all_records.append(_evaluate_variant(
                "V4_FeatureAE_tuned_oracle", category,
                _feature_score_fn(m_v4, extractor, device, V4_TUNED_PARAMS[category]), loaders, res_dir,
            ))

        # 4) V5: Denoising Autoencoder
        v5_path = ckpt_dir / f"{category}_v5_denoising.pth"
        if v5_path.exists():
            m_v5 = _load(ResUpsampleAutoencoder(latent_channels=48), v5_path, device)
            all_records.append(_evaluate_variant(
                "V5_DenoisingAE", category, _pixel_score_fn(m_v5, device, "v2_smooth"), loaders, res_dir
            ))

        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = save_metrics_csv(all_records, res_dir / "ablation_metrics.csv")
    if df.empty:
        print(f"Değerlendirilecek checkpoint bulunamadı: {ckpt_dir}. Önce 'python -m methods.autoencoder.train --version all'.")
        return df

    # Ana tablo: önceden sabitlenmiş varyant (test skoruna göre seçim yapılmaz)
    main_df = df[df["method"] == AE_MAIN_VARIANT].copy()
    if main_df.empty:
        print(f"[UYARI] Ana varyant {AE_MAIN_VARIANT} için checkpoint yok; metrics.csv yazılmadı.")
    else:
        main_df["variant"] = AE_MAIN_VARIANT
        main_df["method"] = "autoencoder"
        main_df.to_csv(res_dir / "metrics.csv", index=False)

    for metric_col in ["image_auroc", "pixel_auroc", "aupro", "dice"]:
        plot_method_comparison(df, metric_col=metric_col, save_path=res_dir / f"ablation_{metric_col}.png", show=False)

    print("\n=== Autoencoder Versiyon Karşılaştırması ===")
    print(df[["category", "method", "image_auroc", "pixel_auroc", "aupro", "dice", "iou", "dice_oracle"]].to_string(index=False))
    return df


if __name__ == "__main__":
    evaluate_all_versions()
