"""PatchCore için en yakın komşu uzaklığı tabanlı anomali haritası hesaplama."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from methods.patchcore.model import GAUSSIAN_SIGMA


@torch.no_grad()
def nearest_neighbor_distances(
    embedding: torch.Tensor,
    memory_bank: torch.Tensor,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Her patch için memory bank'teki en yakın komşuya Öklid uzaklığı.

    Args:
        embedding: (B, h, w, D) test patch gömmeleri.
        memory_bank: (M, D) coreset (aynı cihazda).
    Returns:
        (B, h, w) uzaklıklar.
    """
    b, h, w, d = embedding.shape
    queries = embedding.reshape(-1, d)
    bank_sq = (memory_bank ** 2).sum(dim=1)
    out = torch.empty(queries.shape[0], device=queries.device)
    for start in range(0, queries.shape[0], chunk_size):
        q = queries[start:start + chunk_size]
        # ||q - m||^2 = ||q||^2 - 2 q.m + ||m||^2  (bellek dostu, cdist ile aynı sonuç)
        dist_sq = (q ** 2).sum(dim=1, keepdim=True) - 2.0 * (q @ memory_bank.T) + bank_sq
        out[start:start + chunk_size] = dist_sq.min(dim=1).values.clamp_min(0).sqrt()
    return out.reshape(b, h, w)


def compute_patchcore_anomaly_maps(
    embedding: torch.Tensor,
    memory_bank: torch.Tensor,
    image_size: int,
    sigma: float = GAUSSIAN_SIGMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Görüntü çözünürlüğünde yumuşatılmış anomali haritaları ve görüntü skorları üretir.

    Returns:
        anomaly_maps: (B, image_size, image_size) float32.
        image_scores: (B,) en yüksek patch uzaklığı (referans uygulamadaki görüntü skoru).
    """
    patch_scores = nearest_neighbor_distances(embedding, memory_bank)
    scores = patch_scores.flatten(1).max(dim=1).values.cpu().numpy()
    maps = F.interpolate(
        patch_scores.unsqueeze(1), size=(image_size, image_size), mode="bilinear", align_corners=False
    ).squeeze(1).cpu().numpy()
    maps = np.stack([gaussian_filter(m, sigma=sigma) for m in maps]).astype(np.float32)
    return maps, scores.astype(np.float32)
