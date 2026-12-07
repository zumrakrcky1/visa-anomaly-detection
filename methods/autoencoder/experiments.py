"""Kontrollü ablasyon deneyleri (Mimari örnekleme ve Loss fonksiyonu karşılaştırmaları)."""

import copy
import gc
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config.config import CATEGORIES, PIN_MEMORY, SEED, SPLIT_MODE
from common.data_loader import prepare_category_dataloaders
from common.metrics import evaluate_anomaly_detection, save_metrics_csv
from common.utils import ensure_dir, get_method_dirs
from methods.autoencoder.anomaly_map import compute_reconstruction_residual
from methods.autoencoder.losses import CombinedReconstructionLoss
from methods.autoencoder.model import SamplingAutoencoder
from methods.autoencoder.train import _build_cached_loaders


def _train_or_load_and_eval(
    category: str,
    tag: str,
    model_fn: Callable[[], nn.Module],
    criterion: nn.Module,
    ckpt_path: Path,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    num_epochs: int = 40,
) -> tuple[dict, dict]:
    """Ortak eğitim/yükleme ve v2_smooth değerlendirme döngüsü."""
    torch.manual_seed(SEED)
    model = model_fn().to(device)

    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"[{category} | {tag}] diskten yüklendi.")
    else:
        t0 = time.time()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        best_val = float("inf")
        best_w = copy.deepcopy(model.state_dict())

        print(f"[{category} | {tag}] eğitiliyor ({num_epochs} epoch)...")
        for _ in range(num_epochs):
            model.train()
            for x, y in train_loader:
                x = x.to(device, non_blocking=PIN_MEMORY)
                y = y.to(device, non_blocking=PIN_MEMORY)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device, non_blocking=PIN_MEMORY)
                    y = y.to(device, non_blocking=PIN_MEMORY)
                    val_loss += criterion(model(x), y).item() * x.size(0)
            val_loss /= len(val_loader.dataset)
            if val_loss < best_val:
                best_val = val_loss
                best_w = copy.deepcopy(model.state_dict())
                torch.save(best_w, ckpt_path)

        model.load_state_dict(best_w)
        print(f"  -> Bitti ({time.time() - t0:.1f}s), Best Val: {best_val:.6f}")

    model.eval()
    inps, recs, labels, masks = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            x = batch["image"].to(device, non_blocking=PIN_MEMORY)
            recs.append(model(x).cpu())
            inps.append(batch["image"])
            labels.append(batch["label"].numpy())
            masks.append(batch["mask"][:, 0].numpy())

    inps_t = torch.cat(inps, dim=0)
    recs_t = torch.cat(recs, dim=0)
    labels_arr = np.concatenate(labels)
    masks_arr = np.concatenate(masks)

    scores, amaps = [], []
    for i in range(inps_t.size(0)):
        amap, sc = compute_reconstruction_residual(inps_t[i], recs_t[i], mode="v2_smooth")
        scores.append(sc)
        amaps.append(amap)

    # Dice/IoU eşiği için validation (yalnızca normal) haritaları
    val_maps = []
    with torch.no_grad():
        for x, _ in val_loader:
            recs_v = model(x.to(device, non_blocking=PIN_MEMORY)).cpu()
            for i in range(x.size(0)):
                val_maps.append(compute_reconstruction_residual(x[i], recs_v[i], mode="v2_smooth")[0])

    metrics = evaluate_anomaly_detection(
        labels_arr, np.array(scores), masks_arr, np.array(amaps), val_maps=np.array(val_maps)
    )
    metrics.update({"category": category, "method": tag, "split": SPLIT_MODE})
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    anom_idx = int(np.where(labels_arr == 1)[0][0])
    sample = {
        "orig": inps_t[anom_idx].permute(1, 2, 0).numpy(),
        "gt": masks_arr[anom_idx],
        "rec": recs_t[anom_idx].permute(1, 2, 0).numpy(),
        "amap": amaps[anom_idx],
    }
    return metrics, sample


def run_sampling_experiment(
    device: torch.device,
    categories: list[str] = CATEGORIES,
    num_epochs: int = 40,
) -> tuple[pd.DataFrame, dict]:
    """Stride / MaxPool / AvgPool ve Bilinear / ConvTranspose2d karşılaştırması yapar."""
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    exp_ckpt_dir = ensure_dir(ckpt_dir / "ablation_sampling")

    variants = [
        ("stride_bilinear", "stride", "bilinear"),
        ("maxpool_bilinear", "maxpool", "bilinear"),
        ("avgpool_bilinear", "avgpool", "bilinear"),
        ("stride_transpose", "stride", "transpose"),
    ]
    criterion = CombinedReconstructionLoss(l1_weight=0.5, mse_weight=0.1, ssim_weight=0.4)

    records = []
    sample_outputs = {}

    for cat in categories:
        train_loader, val_loader = _build_cached_loaders(cat)
        test_loader = prepare_category_dataloaders(cat, normalize_imagenet=False)["test"]

        for tag, ds_mode, us_mode in variants:
            m, sample = _train_or_load_and_eval(
                category=cat,
                tag=tag,
                model_fn=lambda d=ds_mode, u=us_mode: SamplingAutoencoder(d, u, latent_channels=48),
                criterion=criterion,
                ckpt_path=exp_ckpt_dir / f"{cat}_{tag}.pth",
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                num_epochs=num_epochs,
            )
            records.append(m)
            sample_outputs[(cat, tag)] = sample

    df = save_metrics_csv(records, res_dir / "exp_sampling.csv")
    return df, sample_outputs


def run_loss_experiment(
    device: torch.device,
    categories: list[str] = CATEGORIES,
    num_epochs: int = 40,
) -> tuple[pd.DataFrame, dict]:
    """Sabit MaxPool+Bilinear mimarisinde MSE, L1, L1+MSE, L1+SSIM ve Combined loss karşılaştırması."""
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    sampling_dir = ensure_dir(ckpt_dir / "ablation_sampling")
    loss_ckpt_dir = ensure_dir(ckpt_dir / "ablation_loss")

    losses = [
        ("MSE", nn.MSELoss()),
        ("L1", nn.L1Loss()),
        ("L1+MSE", CombinedReconstructionLoss(l1_weight=0.5, mse_weight=0.5, ssim_weight=0.0)),
        ("L1+SSIM", CombinedReconstructionLoss(l1_weight=0.5, mse_weight=0.0, ssim_weight=0.5)),
        ("Combined", CombinedReconstructionLoss(l1_weight=0.5, mse_weight=0.1, ssim_weight=0.4)),
    ]

    records = []
    sample_outputs = {}

    for cat in categories:
        train_loader, val_loader = _build_cached_loaders(cat)
        test_loader = prepare_category_dataloaders(cat, normalize_imagenet=False)["test"]

        for tag, criterion in losses:
            # Combined loss + maxpool_bilinear Bölüm 11'de zaten eğitildiyse tekrar eğitme
            if tag == "Combined" and (sampling_dir / f"{cat}_maxpool_bilinear.pth").exists():
                ckpt_path = sampling_dir / f"{cat}_maxpool_bilinear.pth"
            else:
                ckpt_path = loss_ckpt_dir / f"{cat}_{tag.replace('+', '_')}.pth"

            m, sample = _train_or_load_and_eval(
                category=cat,
                tag=tag,
                model_fn=lambda: SamplingAutoencoder("maxpool", "bilinear", latent_channels=48),
                criterion=criterion,
                ckpt_path=ckpt_path,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                num_epochs=num_epochs,
            )
            records.append(m)
            sample_outputs[(cat, tag)] = sample

    df = save_metrics_csv(records, res_dir / "exp_loss.csv")
    return df, sample_outputs


def main() -> None:
    """Örnekleme ve kayıp fonksiyonu ablasyonlarını sırayla çalıştırır.

    Kullanım:
        python -m methods.autoencoder.experiments
    """
    from common.utils import get_device, set_seed

    set_seed()
    device = get_device()
    df_sampling, _ = run_sampling_experiment(device)
    print("\n=== Pooling / Downsampling / Upsampling ===")
    print(df_sampling[["category", "method", "image_auroc", "pixel_auroc", "aupro", "dice"]].to_string(index=False))
    df_loss, _ = run_loss_experiment(device)
    print("\n=== Kayıp Fonksiyonu ===")
    print(df_loss[["category", "method", "image_auroc", "pixel_auroc", "aupro", "dice"]].to_string(index=False))


if __name__ == "__main__":
    main()
