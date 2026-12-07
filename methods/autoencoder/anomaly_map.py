"""Autoencoder için V1, V2 (Smooth / MRRF) ve V4 (Feature Residual) anomali haritası yöntemleri."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from methods.autoencoder.losses import compute_ssim_map


def _top_k_percent_mean(score_map: np.ndarray, top_percent: float = 1.0) -> float:
    """En yüksek %k pikselin ortalamasını alarak tekil gürültüye dayanıklı skor üretir."""
    flat = score_map.ravel()
    k = max(1, int(len(flat) * (top_percent / 100.0)))
    top_vals = np.partition(flat, -k)[-k:]
    return float(np.mean(top_vals))


def gaussian_blur_map(score_map: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    """Anomali haritasındaki yüksek frekanslı piksel gürültüsünü yumuşatır."""
    ksize = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(score_map.astype(np.float32), (ksize, ksize), sigmaX=sigma)


def compute_reconstruction_residual(
    input_tensor: torch.Tensor,
    reconstruction_tensor: torch.Tensor,
    mode: str = "v2_smooth",
) -> tuple[np.ndarray, float]:
    """Tek bir (C, H, W) piksel çiftinden anomali haritası ve görüntü skoru üretir.

    Modes:
        - "v1": Ham L1 farkı |x - x_hat| + max skor.
        - "l1_raw": Ham L1 farkı + top-%1 skor.
        - "mse_raw": Ham MSE farkı (x - x_hat)^2 + top-%1 skor.
        - "v2_smooth": L1 farkı + Gaussian smoothing + top-%1 ortalama skor.
        - "multiscale_l1": Çok ölçekli Gaussian L1 (sigma=1.5, 3.0, 5.0) + top-%1 skor.
        - "ssim": Yapısal benzerlik farkı (1 - SSIM) + Gaussian smoothing + top-%1 skor.
        - "v2_mrrf": Çok ölçekli L1 + SSIM fark füzyonu + top-%1 skor.
        - "fusion_l1_mse_ssim": Çok ölçekli L1 + smoothed MSE + SSIM birleşimi + top-%1 skor.
    """
    inp = input_tensor.detach().cpu()
    rec = reconstruction_tensor.detach().cpu()

    l1_map = torch.abs(inp - rec).mean(dim=0).numpy().astype(np.float32)

    if mode == "v1":
        return l1_map, float(np.max(l1_map))

    if mode == "l1_raw":
        return l1_map, _top_k_percent_mean(l1_map, top_percent=1.0)

    if mode == "mse_raw":
        mse_map = ((inp - rec) ** 2).mean(dim=0).numpy().astype(np.float32)
        return mse_map, _top_k_percent_mean(mse_map, top_percent=1.0)

    if mode == "v2_smooth":
        smooth_map = gaussian_blur_map(l1_map, sigma=2.5)
        return smooth_map, _top_k_percent_mean(smooth_map, top_percent=1.0)

    if mode == "multiscale_l1":
        ms_l1 = (
            0.40 * gaussian_blur_map(l1_map, sigma=1.5)
            + 0.35 * gaussian_blur_map(l1_map, sigma=3.0)
            + 0.25 * gaussian_blur_map(l1_map, sigma=5.0)
        )
        return ms_l1.astype(np.float32), _top_k_percent_mean(ms_l1, top_percent=1.0)

    if mode == "ssim":
        ssim_sim = compute_ssim_map(inp.unsqueeze(0), rec.unsqueeze(0)).squeeze().numpy()
        ssim_err = np.clip(1.0 - ssim_sim, 0.0, 1.0).astype(np.float32)
        ssim_smooth = gaussian_blur_map(ssim_err, sigma=2.0)
        return ssim_smooth.astype(np.float32), _top_k_percent_mean(ssim_smooth, top_percent=1.0)

    if mode == "v2_mrrf":
        ms_l1 = (
            0.40 * gaussian_blur_map(l1_map, sigma=1.5)
            + 0.35 * gaussian_blur_map(l1_map, sigma=3.0)
            + 0.25 * gaussian_blur_map(l1_map, sigma=5.0)
        )
        ssim_sim = compute_ssim_map(inp.unsqueeze(0), rec.unsqueeze(0)).squeeze().numpy()
        ssim_err = np.clip(1.0 - ssim_sim, 0.0, 1.0).astype(np.float32)
        ms_ssim = (
            0.50 * gaussian_blur_map(ssim_err, sigma=1.5)
            + 0.50 * gaussian_blur_map(ssim_err, sigma=3.5)
        )
        fused_map = 0.50 * ms_l1 + 0.50 * (0.25 * ms_ssim)
        return fused_map.astype(np.float32), _top_k_percent_mean(fused_map, top_percent=1.0)

    if mode == "fusion_l1_mse_ssim":
        ms_l1 = (
            0.40 * gaussian_blur_map(l1_map, sigma=1.5)
            + 0.35 * gaussian_blur_map(l1_map, sigma=3.0)
            + 0.25 * gaussian_blur_map(l1_map, sigma=5.0)
        )
        mse_smooth = gaussian_blur_map(((inp - rec) ** 2).mean(dim=0).numpy().astype(np.float32), sigma=2.5)
        ssim_sim = compute_ssim_map(inp.unsqueeze(0), rec.unsqueeze(0)).squeeze().numpy()
        ssim_smooth = gaussian_blur_map(np.clip(1.0 - ssim_sim, 0.0, 1.0).astype(np.float32), sigma=2.0)
        fused = 0.50 * ms_l1 + 0.30 * mse_smooth + 0.20 * (0.25 * ssim_smooth)
        return fused.astype(np.float32), _top_k_percent_mean(fused, top_percent=1.0)

    raise ValueError(f"Bilinmeyen anomaly map modu: {mode}")


def compute_feature_anomaly_map(
    feat_in: torch.Tensor,
    feat_rec: torch.Tensor,
    target_size: tuple[int, int] = (256, 256),
    blur_sigma: float = 4.0,
    metric: str = "l2_cosine",
    top_percent: float = 1.0,
) -> tuple[np.ndarray, float]:
    """V4 (DFR) veya perceptual özellik çifti için yapılandırılabilir anomali haritası üretir.

    metric: "l2", "cosine" veya "l2_cosine"
    """
    f1 = feat_in.detach()
    f2 = feat_rec.detach()

    mse_map = ((f1 - f2) ** 2).mean(dim=1, keepdim=True)
    cos_err = 1.0 - F.cosine_similarity(f1, f2, dim=1).unsqueeze(1)

    if metric == "l2":
        comb = mse_map
    elif metric == "cosine":
        comb = cos_err
    elif metric == "l2_cosine":
        comb = mse_map + 0.5 * cos_err
    else:
        raise ValueError(f"Bilinmeyen feature metriği: {metric}")

    upsampled = F.interpolate(comb, size=target_size, mode="bilinear", align_corners=False)
    raw_map = upsampled.squeeze().cpu().numpy().astype(np.float32)
    smooth_map = gaussian_blur_map(raw_map, sigma=blur_sigma) if blur_sigma > 0 else raw_map
    return smooth_map, _top_k_percent_mean(smooth_map, top_percent=top_percent)
