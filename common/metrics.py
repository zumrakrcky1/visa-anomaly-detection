"""Tüm yöntemler için ortak değerlendirme metrikleri: AUROC, AP, AUPRO, Dice, IoU."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.ndimage import label as connected_components
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from config.config import AUPRO_FPR_LIMIT, PIXEL_THRESHOLD_QUANTILE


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


def compute_image_ap(labels: np.ndarray, image_scores: np.ndarray) -> float:
    """Görüntü düzeyinde Average Precision (PR eğrisi altı alan)."""
    labels = np.asarray(labels).astype(int)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(average_precision_score(labels, np.asarray(image_scores, dtype=float)))


def compute_pixel_ap(gt_masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Piksel düzeyinde Average Precision. Anomali pikselleri çok az olduğundan AUROC'tan daha ayırt edicidir."""
    gt_flat = (np.asarray(gt_masks) > 0.5).astype(int).ravel()
    if len(np.unique(gt_flat)) < 2:
        return float("nan")
    return float(average_precision_score(gt_flat, np.asarray(anomaly_maps, dtype=float).ravel()))


def compute_aupro(
    gt_masks: np.ndarray,
    anomaly_maps: np.ndarray,
    fpr_limit: float = AUPRO_FPR_LIMIT,
) -> float:
    """Per-Region Overlap eğrisinin [0, fpr_limit] aralığındaki normalize alanı (AUPRO).

    MVTec AD / VisA'nın standart konumlandırma metriği (Bergmann et al., 2021). Pixel AUROC
    büyük anomali bölgelerini kayırır; PRO her bağlantılı GT bölgesini eşit ağırlıkla sayar.
    Her eşik için: PRO = GT bölgelerinin ortalama kapsanma oranı, FPR = normal piksellerde
    yanlış pozitif oranı. Eğri tüm eşikler için tek bir sıralamayla, kesin olarak hesaplanır.
    """
    gt = np.asarray(gt_masks) > 0.5
    scores = np.asarray(anomaly_maps, dtype=np.float64)
    if gt.shape != scores.shape:
        raise ValueError(f"Maske ve harita boyutu farklı: {gt.shape} vs {scores.shape}")

    # Her piksel eşiği geçtiğinde FPR'ye ve PRO'ya ne kadar katkı yapar?
    fp_change = np.zeros(gt.shape, dtype=np.float64)
    pro_change = np.zeros(gt.shape, dtype=np.float64)
    structure = np.ones((3, 3), dtype=int)  # 8-komşuluk
    num_regions = 0
    for i in range(gt.shape[0]):
        labeled, n = connected_components(gt[i], structure=structure)
        if n == 0:
            continue
        num_regions += n
        sizes = np.bincount(labeled.ravel())
        region = labeled > 0
        pro_change[i][region] = 1.0 / sizes[labeled[region]]
    fp_change[~gt] = 1.0
    num_ok = float(fp_change.sum())
    if num_regions == 0 or num_ok == 0:
        return float("nan")

    order = np.argsort(scores.ravel(), kind="stable")[::-1]
    sorted_scores = scores.ravel()[order]
    fpr = np.cumsum(fp_change.ravel()[order]) / num_ok
    pro = np.cumsum(pro_change.ravel()[order]) / num_regions

    # Eşit skorlu pikseller aynı eşikte birlikte geçer: her grubun yalnızca son noktasını tut.
    keep = np.append(np.diff(sorted_scores) != 0, True)
    fpr = np.concatenate([[0.0], fpr[keep]])
    pro = np.concatenate([[0.0], pro[keep]])

    # fpr_limit noktasına kadar integre et (sınırda doğrusal ara değer).
    pro_at_limit = np.interp(fpr_limit, fpr, pro)
    inside = fpr < fpr_limit
    x = np.concatenate([fpr[inside], [fpr_limit]])
    y = np.concatenate([pro[inside], [pro_at_limit]])
    area = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))
    # Kusursuz haritada toplama yuvarlaması 1.0000000000000002 verebiliyor
    return float(np.clip(area / fpr_limit, 0.0, 1.0))


def find_optimal_threshold(gt_masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Precision-Recall eğrisi üzerinden maksimum F1 (Dice) eşik değerini bulur.

    DİKKAT: Test maskelerini kullanır ("oracle" eşik). Gerçek kullanımda bu bilgi yoktur;
    yalnızca bilgi amaçlı raporlanmalıdır. Havuzlanmış piksel F1'ini maksimize eder, görüntü
    başına ortalama Dice'ı değil; bu yüzden kesin bir üst sınır değildir.
    Adil eşik için `threshold_from_normal_maps`.
    """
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


def threshold_from_normal_maps(
    normal_maps: np.ndarray,
    quantile: float = PIXEL_THRESHOLD_QUANTILE,
) -> float:
    """Yalnızca normal (validation) görüntülerin anomali haritalarından piksel eşiği seçer.

    Eşik, normal piksel skorlarının `quantile` yüzdeliğidir: normal görüntülerde yaklaşık
    (1 - quantile) oranında yanlış pozitif kabul edilir. Test bilgisi kullanılmaz.
    """
    return float(np.quantile(np.asarray(normal_maps, dtype=np.float64).ravel(), quantile))


def _mean_dice_iou(
    labels: np.ndarray,
    gt_masks: np.ndarray,
    anomaly_maps: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """Eşiklenmiş haritalar için anomali görüntüleri üzerinden ortalama Dice ve IoU."""
    pred_masks = (anomaly_maps >= threshold).astype(np.float32)
    anomaly_indices = np.where(labels == 1)[0]
    if len(anomaly_indices) == 0:
        return compute_dice(gt_masks, pred_masks), compute_iou(gt_masks, pred_masks)
    dice = float(np.mean([compute_dice(gt_masks[i], pred_masks[i]) for i in anomaly_indices]))
    iou = float(np.mean([compute_iou(gt_masks[i], pred_masks[i]) for i in anomaly_indices]))
    return dice, iou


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
    val_maps: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Tüm ortak metrikleri toplu hesaplar.

    Dice/IoU eşiği öncelik sırasıyla:
        1. `threshold` verildiyse o,
        2. `val_maps` (validation NORMAL görüntülerinin haritaları) verildiyse onların yüzdeliği,
        3. hiçbiri yoksa test maskelerinden seçilen oracle eşik (uyarı verilir).
    Oracle eşikli Dice/IoU her durumda ayrıca `dice_oracle` / `iou_oracle` olarak raporlanır.
    """
    labels = np.asarray(labels).astype(int)
    image_scores = np.asarray(image_scores).astype(float)
    gt_masks = np.asarray(gt_masks)
    anomaly_maps = np.asarray(anomaly_maps).astype(float)

    oracle_threshold = find_optimal_threshold(gt_masks, anomaly_maps)
    if threshold is not None:
        threshold_source = "given"
    elif val_maps is not None:
        threshold = threshold_from_normal_maps(val_maps)
        threshold_source = "val_normal_quantile"
    else:
        print("[UYARI] Eşik için val_maps verilmedi; Dice/IoU oracle (test maskeli) eşikle hesaplanıyor.")
        threshold = oracle_threshold
        threshold_source = "oracle"

    dice, iou = _mean_dice_iou(labels, gt_masks, anomaly_maps, threshold)
    dice_oracle, iou_oracle = _mean_dice_iou(labels, gt_masks, anomaly_maps, oracle_threshold)

    return {
        "image_auroc": compute_image_auroc(labels, image_scores),
        "image_ap": compute_image_ap(labels, image_scores),
        "pixel_auroc": compute_pixel_auroc(gt_masks, anomaly_maps),
        "pixel_ap": compute_pixel_ap(gt_masks, anomaly_maps),
        "aupro": compute_aupro(gt_masks, anomaly_maps),
        "dice": dice,
        "iou": iou,
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "dice_oracle": dice_oracle,
        "iou_oracle": iou_oracle,
        "threshold_oracle": float(oracle_threshold),
    }


def save_metrics_csv(records: list[dict], save_path: str | Path) -> pd.DataFrame:
    """Sonuç listesini CSV olarak kaydeder ve DataFrame döndürür."""
    df = pd.DataFrame(records)
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
