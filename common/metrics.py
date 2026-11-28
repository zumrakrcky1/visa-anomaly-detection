"""Tüm yöntemler için ortak değerlendirme metrikleri: AUROC, Dice, IoU."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score


def compute_image_auroc(labels: np.ndarray, image_scores: np.ndarray) -> float:
    """Görüntü düzeyinde (Image-level) AUROC hesaplar."""
    labels = np.asarray(labels).astype(int)
    image_scores = np.asarray(image_scores).astype(float)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, image_scores))


def compute_pixel_auroc(gt_masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Piksel düzeyinde (Pixel-level) AUROC hesaplar."""
    gt_flat = (np.asarray(gt_masks) > 0.5).astype(int).ravel()
    pred_flat = np.asarray(anomaly_maps).astype(float).ravel()
    if len(np.unique(gt_flat)) < 2:
        return float("nan")
    return float(roc_auc_score(gt_flat, pred_flat))


def find_optimal_threshold(gt_masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Precision-Recall eğrisi üzerinden maksimum F1 (Dice) eşik değerini bulur."""
    gt_flat = (np.asarray(gt_masks) > 0.5).astype(int).ravel()
    pred_flat = np.asarray(anomaly_maps).astype(float).ravel()
    if len(np.unique(gt_flat)) < 2:
        return float(np.percentile(pred_flat, 95))

    precisions, recalls, thresholds = precision_recall_curve(gt_flat, pred_flat)
    denom = precisions + recalls
    f1_scores = np.divide(
        2 * precisions * recalls,
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    if len(thresholds) == 0:
        return float(np.mean(pred_flat))
    best_idx = int(np.argmax(f1_scores[:-1])) if len(f1_scores) > 1 else 0
    return float(thresholds[best_idx])


def compute_dice(gt_mask: np.ndarray, pred_mask: np.ndarray, eps: float = 1e-8) -> float:
    """İkili (binary) maskeler için Dice katsayısı hesaplar."""
    gt = (np.asarray(gt_mask) > 0.5).astype(np.float32)
    pred = (np.asarray(pred_mask) > 0.5).astype(np.float32)
    intersection = float(np.sum(gt * pred))
    return (2.0 * intersection + eps) / (float(np.sum(gt)) + float(np.sum(pred)) + eps)


def compute_iou(gt_mask: np.ndarray, pred_mask: np.ndarray, eps: float = 1e-8) -> float:
    """İkili (binary) maskeler için IoU (Jaccard) skoru hesaplar."""
    gt = (np.asarray(gt_mask) > 0.5).astype(np.float32)
    pred = (np.asarray(pred_mask) > 0.5).astype(np.float32)
    intersection = float(np.sum(gt * pred))
    union = float(np.sum((gt + pred) > 0))
    return (intersection + eps) / (union + eps)


def evaluate_anomaly_detection(
    labels: np.ndarray,
    image_scores: np.ndarray,
    gt_masks: np.ndarray,
    anomaly_maps: np.ndarray,
    threshold: Optional[float] = None,
) -> dict[str, float]:
    """Image AUROC, Pixel AUROC, Dice ve IoU metriklerini toplu hesaplar."""
    labels = np.asarray(labels).astype(int)
    image_scores = np.asarray(image_scores).astype(float)
    gt_masks = np.asarray(gt_masks)
    anomaly_maps = np.asarray(anomaly_maps).astype(float)

    img_auroc = compute_image_auroc(labels, image_scores)
    pix_auroc = compute_pixel_auroc(gt_masks, anomaly_maps)

    if threshold is None:
        threshold = find_optimal_threshold(gt_masks, anomaly_maps)

    pred_masks = (anomaly_maps >= threshold).astype(np.float32)
    anomaly_indices = np.where(labels == 1)[0]

    if len(anomaly_indices) > 0:
        dice = float(np.mean([compute_dice(gt_masks[i], pred_masks[i]) for i in anomaly_indices]))
        iou = float(np.mean([compute_iou(gt_masks[i], pred_masks[i]) for i in anomaly_indices]))
    else:
        dice = compute_dice(gt_masks, pred_masks)
        iou = compute_iou(gt_masks, pred_masks)

    return {
        "image_auroc": img_auroc,
        "pixel_auroc": pix_auroc,
        "dice": dice,
        "iou": iou,
        "threshold": float(threshold),
    }


def save_metrics_csv(records: list[dict], save_path: str | Path) -> pd.DataFrame:
    """Sonuç listesini CSV olarak kaydeder ve DataFrame döndürür."""
    df = pd.DataFrame(records)
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
