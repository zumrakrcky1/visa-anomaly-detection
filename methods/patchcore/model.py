"""PatchCore: önceden eğitilmiş CNN'in yerel patch özellikleri + coreset memory bank.

Referans: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.

Fikir:
    1. ImageNet üzerinde eğitilmiş WideResNet50'nin orta seviye katmanlarından (layer2, layer3)
       özellik çıkarılır. Her konumun 3x3 komşuluğu ortalanarak (yerel bağlam) patch özelliği
       elde edilir; layer3, layer2 çözünürlüğüne büyütülüp birleştirilir.
    2. Tüm normal eğitim görüntülerinin patch özellikleri bir "memory bank"te toplanır.
    3. Memory bank, greedy k-center coreset seçimiyle küçültülür: uzayı en iyi kapsayan
       alt küme tutulur (rastgele seçimden çok daha az bilgi kaybı).
    4. Testte her patch'in memory bank'teki en yakın komşusuna uzaklığı anomali skorudur;
       görüntü skoru en yüksek patch skorudur.

Ağ hiç eğitilmez (ağırlıklar donuk); "eğitim" memory bank oluşturmaktır.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from config.config import SEED

BACKBONE_NAME = "wide_resnet50_2"
# Katman başına ve son patch gömme boyutu (referans uygulamadaki 1024 / 1024 ayarı)
LAYER_EMBED_DIM = 1024
EMBED_DIM = 1024
# Yerel komşuluk (patch) boyutu: her konumun 3x3 çevresi ortalanır
PATCH_SIZE = 3
# Coreset seçiminde mesafeleri hızlandırmak için kullanılan rastgele izdüşüm boyutu
CORESET_PROJECTION_DIM = 128
# Anomali haritasına uygulanan Gaussian yumuşatmanın standart sapması (makalede 4)
GAUSSIAN_SIGMA = 4


class PatchCoreModel(nn.Module):
    """Donuk WideResNet50 omurgasından PatchCore patch gömmeleri çıkarır."""

    def __init__(self):
        super().__init__()
        backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.local_pool = nn.AvgPool2d(PATCH_SIZE, stride=1, padding=PATCH_SIZE // 2)

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "PatchCoreModel":
        """Omurga her zaman eval modunda kalır (BatchNorm istatistikleri değişmemeli)."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) görüntü -> (B, H/8, W/8, EMBED_DIM) patch gömmeleri (256 girişte 32x32)."""
        x = self.stem(x)
        f2 = self.layer2(self.layer1(x))   # (B,  512, H/8,  W/8)
        f3 = self.layer3(f2)               # (B, 1024, H/16, W/16)

        f2 = self.local_pool(f2)
        f3 = F.interpolate(self.local_pool(f3), size=f2.shape[-2:], mode="bilinear", align_corners=False)

        b, _, h, w = f2.shape
        layers = []
        for f in (f2, f3):
            f = f.permute(0, 2, 3, 1).reshape(b * h * w, 1, -1)        # (N, 1, C)
            layers.append(F.adaptive_avg_pool1d(f, LAYER_EMBED_DIM))    # (N, 1, 1024)
        emb = torch.cat(layers, dim=1).reshape(b * h * w, 1, -1)       # (N, 1, 2048)
        emb = F.adaptive_avg_pool1d(emb, EMBED_DIM).squeeze(1)          # (N, 1024)
        return emb.reshape(b, h, w, EMBED_DIM)


@torch.no_grad()
def greedy_coreset_indices(
    features: torch.Tensor,
    ratio: float,
    device: torch.device,
    projection_dim: int = CORESET_PROJECTION_DIM,
    seed: int = SEED,
) -> torch.Tensor:
    """Greedy k-center coreset: her adımda mevcut seçime en uzak noktayı ekler.

    Mesafeler, Johnson-Lindenstrauss gereği mesafeleri yaklaşık koruyan rastgele bir
    izdüşümle (D -> projection_dim) hesaplanır; böylece GPU belleği ve süre küçük kalır.

    Args:
        features: (N, D) memory bank (CPU'da olabilir).
        ratio: tutulacak oran (0, 1].
    Returns:
        (K,) seçilen indeksler (CPU, long).
    """
    n = features.shape[0]
    k = max(1, int(n * ratio))
    if k >= n:
        return torch.arange(n)

    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(features.shape[1], projection_dim, generator=generator) / projection_dim ** 0.5
    projection = projection.to(device)

    # İzdüşümü parça parça hesapla (tüm memory bank'i GPU'ya taşımadan)
    projected = torch.empty(n, projection_dim, device=device)
    for start in range(0, n, 65536):
        chunk = features[start:start + 65536].to(device, dtype=torch.float32)
        projected[start:start + 65536] = chunk @ projection

    sq_norms = (projected ** 2).sum(dim=1)
    selected = torch.empty(k, dtype=torch.long, device=device)
    current = torch.randint(n, (1,), generator=generator).to(device).squeeze(0)
    min_dist = torch.full((n,), float("inf"), device=device)
    # Döngü tamamen GPU'da kalır (.item() ile her adımda CPU senkronizasyonu yapılmaz)
    for i in range(k):
        selected[i] = current
        dist = sq_norms - 2.0 * (projected @ projected[current]) + sq_norms[current]
        torch.minimum(min_dist, dist, out=min_dist)
        current = torch.argmax(min_dist)
    return selected.cpu()
