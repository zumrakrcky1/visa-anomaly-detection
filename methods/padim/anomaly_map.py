"""PaDiM için Mahalanobis uzaklığı tabanlı anomali haritası hesaplama."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from methods.padim.model import GAUSSIAN_SIGMA


def mahalanobis_distance_map(
    embedding: torch.Tensor,
    mean: torch.Tensor,
    cov_inv: torch.Tensor,
) -> torch.Tensor:
    """Her konum için Mahalanobis uzaklığı: sqrt((x - mu)^T Sigma^-1 (x - mu)).

    Args:
        embedding: (B, d, H, W) test gömmeleri.
        mean: (L, d) konum başına ortalama (L = H * W).
        cov_inv: (L, d, d) konum başına ters kovaryans.
    Returns:
        (B, H, W) uzaklık haritası.
    """
    b, _, h, w = embedding.shape
    delta = embedding.flatten(2).permute(2, 0, 1) - mean.unsqueeze(1)  # (L, B, d)
    weighted = torch.bmm(delta, cov_inv)                                # (L, B, d)
    dist_sq = (weighted * delta).sum(dim=-1).clamp_min(0)               # (L, B)
    return dist_sq.sqrt().transpose(0, 1).reshape(b, h, w)


def compute_padim_anomaly_maps(
    embedding: torch.Tensor,
    mean: torch.Tensor,
    cov_inv: torch.Tensor,
    image_size: int,
    sigma: float = GAUSSIAN_SIGMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Görüntü çözünürlüğünde yumuşatılmış anomali haritaları ve görüntü skorları üretir.

    Returns:
        anomaly_maps: (B, image_size, image_size) float32.
        image_scores: (B,) her haritanın maksimum değeri (makaledeki görüntü skoru).
    """
    dist = mahalanobis_distance_map(embedding, mean, cov_inv)
    dist = F.interpolate(
        dist.unsqueeze(1), size=(image_size, image_size), mode="bilinear", align_corners=False
    ).squeeze(1)
    maps = dist.cpu().numpy().astype(np.float32)
    maps = np.stack([gaussian_filter(m, sigma=sigma) for m in maps]).astype(np.float32)
    scores = maps.reshape(maps.shape[0], -1).max(axis=1)
    return maps, scores
