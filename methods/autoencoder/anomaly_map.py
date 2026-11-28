"""Autoencoder için reconstruction residual (anomali haritası) hesaplama."""

import numpy as np
import torch


def compute_reconstruction_residual(
    input_tensor: torch.Tensor,
    reconstruction_tensor: torch.Tensor,
) -> tuple[np.ndarray, float]:
    """Tek bir (C, H, W) tensor çiftinden ham anomali haritası ve görüntü skoru üretir.

    Returns:
        residual_map: (H, W) boyutunda piksel bazlı mutlak fark haritası.
        image_score: Görüntü düzeyi anomali skoru (maksimum residual değeri).
    """
    residual = torch.abs(input_tensor.detach().cpu() - reconstruction_tensor.detach().cpu())
    residual_map = residual.mean(dim=0).numpy().astype(np.float32)
    image_score = float(np.max(residual_map))
    return residual_map, image_score
