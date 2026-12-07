"""Autoencoder değerlendirme ve V1 / V2 / V3 / V4 ablasyon karşılaştırması.

Kullanım:
    python -m methods.autoencoder.test
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from config.config import CATEGORIES, IMAGE_SIZE, PIN_MEMORY
from common.data_loader import prepare_category_dataloaders
from common.metrics import evaluate_anomaly_detection, save_metrics_csv
from common.utils import get_device, get_method_dirs, set_seed
from common.visualization import plot_anomaly_sample, plot_method_comparison
from methods.autoencoder.anomaly_map import compute_feature_anomaly_map, compute_reconstruction_residual
from methods.autoencoder.model import ConvAutoencoder, FeatureAutoencoder, ResNetFeatureExtractor, ResUpsampleAutoencoder


# Aşama 7b'de bulunan kategoriye özel en iyi V4 harita ayarları
V4_TUNED_PARAMS = {
    "capsules":   {"metric": "l2_cosine", "blur_sigma": 1.0, "top_percent": 1.0},
    "pipe_fryum": {"metric": "cosine",    "blur_sigma": 4.0, "top_percent": 0.2},
    "pcb1":       {"metric": "l2_cosine", "blur_sigma": 2.5, "top_percent": 0.5},
}


def _collect_pixel_outputs(model: torch.nn.Module, test_loader, device: torch.device):
    inputs_list, recons_list, labels_list, masks_list = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            imgs = batch["image"].to(device, non_blocking=PIN_MEMORY)
            recs = model(imgs).cpu()
            inputs_list.append(batch["image"])
            recons_list.append(recs)
            labels_list.append(batch["label"].numpy())
            masks_list.append(batch["mask"][:, 0].numpy())
    return (
        torch.cat(inputs_list, dim=0),
        torch.cat(recons_list, dim=0),
        np.concatenate(labels_list, axis=0),
        np.concatenate(masks_list, axis=0),
    )


def _save_visual_samples(
    variant: str,
    category: str,
    inputs_cat: torch.Tensor,
    labels_cat: np.ndarray,
    masks_cat: np.ndarray,
    maps_cat: np.ndarray,
    res_dir: Path,
    recons_cat: torch.Tensor | None = None,
    num_vis: int = 2,
) -> None:
    saved = 0
    for i in range(len(labels_cat)):
        if labels_cat[i] != 1:
            continue
        plot_anomaly_sample(
            original_rgb=inputs_cat[i].permute(1, 2, 0).numpy(),
            ground_truth=masks_cat[i],
            anomaly_map=maps_cat[i],
            reconstruction=recons_cat[i].permute(1, 2, 0).numpy() if recons_cat is not None else None,
            title=f"{variant} | {category.upper()} | Sample {saved + 1}",
            save_path=res_dir / f"{category}_{variant}_sample_{saved + 1}.png",
            show=False,
        )
        saved += 1
        if saved >= num_vis:
            break


def evaluate_all_versions() -> pd.DataFrame:
    set_seed()
    device = get_device()
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    extractor = ResNetFeatureExtractor(out_size=(64, 64)).to(device)

    all_records: list[dict] = []

    for category in CATEGORIES:
        loaders = prepare_category_dataloaders(category, normalize_imagenet=False)
        test_loader = loaders["test"]

        # 1) V1 & V2: ConvAutoencoder
        v1_path = ckpt_dir / f"{category}_autoencoder.pth"
        if v1_path.exists():
            m_v1 = ConvAutoencoder().to(device)
            m_v1.load_state_dict(torch.load(v1_path, map_location=device, weights_only=True))
            m_v1.eval()
            inps, recs, labels, masks = _collect_pixel_outputs(m_v1, test_loader, device)

            for mode, tag in [("v1", "V1_ConvAE_raw"), ("v2_smooth", "V2_ConvAE_smooth")]:
                scores, amaps = [], []
                for i in range(inps.size(0)):
                    amap, sc = compute_reconstruction_residual(inps[i], recs[i], mode=mode)
                    scores.append(sc)
                    amaps.append(amap)
                amaps_arr = np.array(amaps)
                metrics = evaluate_anomaly_detection(labels, np.array(scores), masks, amaps_arr)
                metrics["method"] = tag
                metrics["category"] = category
                all_records.append(metrics)

        # 2) V3: ResUpsampleAutoencoder (pixel smooth + perceptual ResNet residual)
        v3_path = ckpt_dir / f"{category}_res_autoencoder.pth"
        if v3_path.exists():
            m_v3 = ResUpsampleAutoencoder(latent_channels=48).to(device)
            m_v3.load_state_dict(torch.load(v3_path, map_location=device, weights_only=True))
            m_v3.eval()
            inps, recs, labels, masks = _collect_pixel_outputs(m_v3, test_loader, device)

            # V3_ResAE_smooth
            scores, amaps = [], []
            for i in range(inps.size(0)):
                amap, sc = compute_reconstruction_residual(inps[i], recs[i], mode="v2_smooth")
                scores.append(sc)
                amaps.append(amap)
            amaps_arr = np.array(amaps)
            metrics = evaluate_anomaly_detection(labels, np.array(scores), masks, amaps_arr)
            metrics["method"] = "V3_ResAE_smooth"
            metrics["category"] = category
            all_records.append(metrics)
            _save_visual_samples("V3_ResAE_smooth", category, inps, labels, masks, amaps_arr, res_dir, recons_cat=recs)

            # V3_ResAE_perceptual (ResNet18 katman farkı)
            p_scores, p_maps = [], []
            with torch.no_grad():
                for i in range(0, inps.size(0), 32):
                    f_in = extractor(inps[i:i + 32].to(device))
                    f_rec = extractor(recs[i:i + 32].to(device))
                    for j in range(f_in.size(0)):
                        amap, sc = compute_feature_anomaly_map(
                            f_in[j:j + 1], f_rec[j:j + 1], target_size=(IMAGE_SIZE, IMAGE_SIZE), blur_sigma=4.0
                        )
                        p_scores.append(sc)
                        p_maps.append(amap)
            p_maps_arr = np.array(p_maps)
            metrics = evaluate_anomaly_detection(labels, np.array(p_scores), masks, p_maps_arr)
            metrics["method"] = "V3_ResAE_perceptual"
            metrics["category"] = category
            all_records.append(metrics)

        # 3) V4: FeatureAutoencoder (standart ve kategoriye özel ayarlı)
        v4_path = ckpt_dir / f"{category}_feat_autoencoder.pth"
        if v4_path.exists():
            m_v4 = FeatureAutoencoder(in_channels=extractor.out_channels, latent_channels=64).to(device)
            m_v4.load_state_dict(torch.load(v4_path, map_location=device, weights_only=True))
            m_v4.eval()

            inps_list, labels_list, masks_list, f_in_list, f_rec_list = [], [], [], [], []
            with torch.no_grad():
                for batch in test_loader:
                    imgs = batch["image"].to(device, non_blocking=PIN_MEMORY)
                    f_in = extractor(imgs)
                    f_rec = m_v4(f_in)
                    f_in_list.append(f_in.cpu())
                    f_rec_list.append(f_rec.cpu())
                    inps_list.append(batch["image"])
                    labels_list.append(batch["label"].numpy())
                    masks_list.append(batch["mask"][:, 0].numpy())

            inps_cat = torch.cat(inps_list, dim=0)
            labels_cat = np.concatenate(labels_list, axis=0)
            masks_cat = np.concatenate(masks_list, axis=0)
            f_in_cat = torch.cat(f_in_list, dim=0)
            f_rec_cat = torch.cat(f_rec_list, dim=0)

            for tag, params in [
                ("V4_FeatureAE", {"metric": "l2_cosine", "blur_sigma": 4.0, "top_percent": 1.0}),
                ("V4_FeatureAE_tuned", V4_TUNED_PARAMS[category]),
            ]:
                f_scores, f_maps = [], []
                for j in range(f_in_cat.size(0)):
                    amap, sc = compute_feature_anomaly_map(
                        f_in_cat[j:j + 1],
                        f_rec_cat[j:j + 1],
                        target_size=(IMAGE_SIZE, IMAGE_SIZE),
                        blur_sigma=params["blur_sigma"],
                        metric=params["metric"],
                        top_percent=params["top_percent"],
                    )
                    f_scores.append(sc)
                    f_maps.append(amap)
                f_maps_arr = np.array(f_maps)
                metrics = evaluate_anomaly_detection(labels_cat, np.array(f_scores), masks_cat, f_maps_arr)
                metrics["method"] = tag
                metrics["category"] = category
                all_records.append(metrics)
                _save_visual_samples(tag, category, inps_cat, labels_cat, masks_cat, f_maps_arr, res_dir)

        # 4) V5: Denoising Autoencoder
        v5_path = ckpt_dir / f"{category}_v5_denoising.pth"
        if v5_path.exists():
            m_v5 = ResUpsampleAutoencoder(latent_channels=48).to(device)
            m_v5.load_state_dict(torch.load(v5_path, map_location=device, weights_only=True))
            m_v5.eval()
            inps, recs, labels, masks = _collect_pixel_outputs(m_v5, test_loader, device)

            scores, amaps = [], []
            for i in range(inps.size(0)):
                amap, sc = compute_reconstruction_residual(inps[i], recs[i], mode="v2_smooth")
                scores.append(sc)
                amaps.append(amap)
            amaps_arr = np.array(amaps)
            metrics = evaluate_anomaly_detection(labels, np.array(scores), masks, amaps_arr)
            metrics["method"] = "V5_DenoisingAE"
            metrics["category"] = category
            all_records.append(metrics)
            _save_visual_samples("V5_DenoisingAE", category, inps, labels, masks, amaps_arr, res_dir, recons_cat=recs)

    df = save_metrics_csv(all_records, res_dir / "ablation_metrics.csv")

    # En yüksek ortalama Image AUROC veren varyantı ana metrics.csv olarak da kaydet
    if not df.empty:
        best_method = df.groupby("method")["image_auroc"].mean().idxmax()
        best_df = df[df["method"] == best_method].copy()
        best_df["method"] = "autoencoder"
        best_df.to_csv(res_dir / "metrics.csv", index=False)

        for metric_col in ["image_auroc", "pixel_auroc", "dice"]:
            plot_method_comparison(
                df,
                metric_col=metric_col,
                save_path=res_dir / f"ablation_{metric_col}.png",
                show=False,
            )

    print("\n=== Autoencoder Versiyon Karşılaştırması ===")
    print(df[["category", "method", "image_auroc", "pixel_auroc", "dice", "iou"]].to_string(index=False))
    return df


if __name__ == "__main__":
    evaluate_all_versions()
