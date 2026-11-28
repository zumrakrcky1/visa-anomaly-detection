"""Ortak görselleştirme yardımcıları: loss grafikleri, anomaly map ve karşılaştırma."""

from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def normalize_anomaly_map(anomaly_map: np.ndarray) -> np.ndarray:
    """Anomali haritasını görselleştirme için [0, 1] aralığına normalize eder."""
    arr = np.asarray(anomaly_map, dtype=np.float32)
    min_val, max_val = float(arr.min()), float(arr.max())
    if max_val - min_val < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - min_val) / (max_val - min_val)


def create_heatmap_overlay(
    original_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """RGB görüntü üzerine JET ısı haritası bindirir."""
    norm_map = normalize_anomaly_map(anomaly_map)
    uint8_map = (norm_map * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(uint8_map, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    img_uint8 = (
        (original_rgb * 255).astype(np.uint8)
        if original_rgb.dtype != np.uint8
        else original_rgb
    )
    return cv2.addWeighted(img_uint8, 1.0 - alpha, heatmap, alpha, 0)


def plot_training_curves(
    train_losses: list[float],
    val_losses: list[float],
    title: str,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> None:
    """Train ve Validation loss eğrilerini çizer ve isteğe bağlı kaydeder."""
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=150)

    if show:
        plt.show()
    else:
        plt.close()


def plot_anomaly_sample(
    original_rgb: np.ndarray,
    ground_truth: np.ndarray,
    anomaly_map: np.ndarray,
    title: str,
    reconstruction: Optional[np.ndarray] = None,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> None:
    """Original, Ground Truth, (varsa Reconstruction), Anomaly Map ve Overlay görselleştirir."""
    norm_map = normalize_anomaly_map(anomaly_map)
    overlay = create_heatmap_overlay(original_rgb, norm_map)

    panels = [
        ("Original Image", original_rgb, None),
        ("Ground Truth Mask", ground_truth, "gray"),
    ]
    if reconstruction is not None:
        panels.append(("Reconstruction", reconstruction, None))
    panels.extend([
        ("Anomaly Map", norm_map, "jet"),
        ("Overlay", overlay, None),
    ])

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.5))
    for ax, (panel_title, data, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(panel_title)
        ax.axis("off")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_method_comparison(
    df: pd.DataFrame,
    metric_col: str = "image_auroc",
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> None:
    """Birden fazla yöntemin kategori bazlı metriklerini çubuk grafikle karşılaştırır."""
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x="category", y=metric_col, hue="method")
    plt.ylim(0.0, 1.05)
    plt.title(f"Method Comparison - {metric_col}")
    plt.tight_layout()

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=150)

    if show:
        plt.show()
    else:
        plt.close()
