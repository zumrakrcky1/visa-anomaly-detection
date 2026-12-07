"""Ortak metriklerin doğruluk testleri (veri seti gerektirmez).

Çalıştırma:
    python -m pytest tests
"""

import numpy as np
import pytest
from scipy.ndimage import label

from common.metrics import (
    compute_aupro,
    compute_dice,
    compute_iou,
    evaluate_anomaly_detection,
    threshold_from_normal_maps,
)


def _aupro_brute_force(gt: np.ndarray, scores: np.ndarray, fpr_limit: float = 0.3) -> float:
    """Her eşiği tek tek deneyen yavaş ama doğrudan AUPRO tanımı."""
    regions = []
    for i in range(len(gt)):
        lab, n = label(gt[i], structure=np.ones((3, 3)))
        regions += [(i, lab == k) for k in range(1, n + 1)]
    ok = ~gt
    fprs, pros = [0.0], [0.0]
    for t in np.unique(scores)[::-1]:
        pred = scores >= t
        fprs.append(pred[ok].mean())
        pros.append(np.mean([pred[i][m].mean() for i, m in regions]))
    fprs, pros = np.array(fprs), np.array(pros)
    inside = fprs < fpr_limit
    x = np.r_[fprs[inside], fpr_limit]
    y = np.r_[pros[inside], np.interp(fpr_limit, fprs, pros)]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) / fpr_limit)


def _toy_masks() -> np.ndarray:
    gt = np.zeros((4, 12, 12), dtype=bool)
    gt[0, 2:5, 2:6] = True
    gt[0, 8:10, 8:11] = True   # aynı görüntüde ikinci bölge
    gt[2, 5:9, 1:3] = True     # 1 ve 3 numaralı görüntüler tamamen normal
    return gt


@pytest.mark.parametrize("seed", range(5))
def test_aupro_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    gt = _toy_masks()
    # Eşit skorlar (tie) da içeren tamsayı haritalar
    scores = rng.integers(0, 20, size=gt.shape).astype(float) + gt * rng.integers(0, 8, size=gt.shape)
    assert compute_aupro(gt, scores) == pytest.approx(_aupro_brute_force(gt, scores), abs=1e-9)


def test_aupro_perfect_and_random():
    rng = np.random.default_rng(0)
    gt = _toy_masks()
    assert compute_aupro(gt, gt + 0.1 * rng.random(gt.shape)) == pytest.approx(1.0)
    big_gt = rng.random((20, 64, 64)) > 0.97
    # Rastgele harita: PRO ≈ FPR, normalize alan ≈ 0.15
    assert compute_aupro(big_gt, rng.random(big_gt.shape)) == pytest.approx(0.15, abs=0.02)


def test_aupro_no_anomaly_is_nan():
    assert np.isnan(compute_aupro(np.zeros((2, 8, 8)), np.random.rand(2, 8, 8)))


def test_dice_iou():
    gt = np.zeros((10, 10)); gt[:5] = 1
    pred = np.zeros((10, 10)); pred[:5, :5] = 1
    assert compute_dice(gt, pred) == pytest.approx(2 * 25 / (50 + 25))
    assert compute_iou(gt, pred) == pytest.approx(25 / 50)


def test_threshold_uses_only_normal_maps():
    normal = np.arange(1000, dtype=float).reshape(10, 10, 10)
    assert threshold_from_normal_maps(normal, quantile=0.99) == pytest.approx(np.quantile(normal, 0.99))


def test_evaluate_threshold_sources():
    rng = np.random.default_rng(1)
    gt = _toy_masks().astype(float)
    labels = (gt.reshape(4, -1).max(1) > 0).astype(int)
    maps = rng.random(gt.shape) + gt
    scores = maps.reshape(4, -1).max(1)

    with_val = evaluate_anomaly_detection(labels, scores, gt, maps, val_maps=rng.random((3, 12, 12)))
    assert with_val["threshold_source"] == "val_normal_quantile"
    assert with_val["threshold"] < 1.0  # normal haritalar [0, 1) aralığında

    oracle = evaluate_anomaly_detection(labels, scores, gt, maps)
    assert oracle["threshold_source"] == "oracle"
    assert oracle["dice"] == pytest.approx(oracle["dice_oracle"])

    for key in ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro"):
        assert 0.0 <= with_val[key] <= 1.0
