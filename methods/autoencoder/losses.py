"""Kayıp fonksiyonları ve diferansiyellenebilir SSIM yardımcıları."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim_map(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Piksel bazlı SSIM benzerlik haritası döndürür: (B, 1, H, W), [~0, 1] aralığı."""
    channels = img1.size(1)
    window = _gaussian_window(window_size, sigma, channels, img1.device, img1.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_per_channel = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return ssim_per_channel.mean(dim=1, keepdim=True).clamp(0.0, 1.0)


class CombinedReconstructionLoss(nn.Module):
    """L1 + MSE + (1 - SSIM) birleşik kayıp fonksiyonu (keskin kenar & doku için)."""

    def __init__(self, l1_weight: float = 0.4, mse_weight: float = 0.2, ssim_weight: float = 0.4):
        super().__init__()
        self.l1_weight = l1_weight
        self.mse_weight = mse_weight
        self.ssim_weight = ssim_weight
        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss_l1 = self.l1(pred, target)
        loss_mse = self.mse(pred, target)
        ssim_val = compute_ssim_map(pred, target).mean()
        loss_ssim = 1.0 - ssim_val
        return self.l1_weight * loss_l1 + self.mse_weight * loss_mse + self.ssim_weight * loss_ssim
