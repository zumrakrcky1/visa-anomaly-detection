"""PaDiM model tanımı: önceden eğitilmiş ResNet18 özellikleri + konum başına Gauss dağılımı.

Referans: Defard et al., "PaDiM: a Patch Distribution Modeling Framework for
Anomaly Detection and Localization", ICPR 2020.

Fikir:
    1. ImageNet üzerinde eğitilmiş bir CNN'in ara katmanlarından (layer1-3) özellik
       haritası çıkarılır ve aynı çözünürlüğe getirilip birleştirilir.
    2. Her piksel konumu (i, j) için normal eğitim görüntülerinin özellik vektörlerinden
       bir çok değişkenli Gauss dağılımı N(mu_ij, Sigma_ij) kestirilir.
    3. Testte her konumun bu dağılıma Mahalanobis uzaklığı anomali skorudur.

Ağ hiç eğitilmez (ağırlıklar donuk); "eğitim" yalnızca ortalama ve kovaryans hesabıdır.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from config.config import SEED

BACKBONE_NAME = "resnet18"
# ResNet18 layer1 + layer2 + layer3 kanal sayıları: 64 + 128 + 256 = 448
FULL_FEATURE_DIM = 448
# Makaledeki "R18-Rd100" ayarı: 448 kanaldan rastgele 100 tanesi kullanılır.
# Hem bellek (4 GB GPU) hem de kovaryans tersinin kararlılığı için gereklidir.
REDUCED_DIM = 100
# Kovaryans matrisinin tersinin alınabilmesi için köşegene eklenen düzenlileştirme (makalede 0.01)
COV_EPS = 0.01
# Anomali haritasına uygulanan Gaussian yumuşatmanın standart sapması (makalede 4)
GAUSSIAN_SIGMA = 4


class PaDiMModel(nn.Module):
    """Donuk ResNet18 omurgasından PaDiM gömme (embedding) vektörleri çıkarır."""

    def __init__(self, reduced_dim: int = REDUCED_DIM, seed: int = SEED):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        # Rastgele kanal seçimi sabit seed ile yapılır; test aynı kanalları kullanmalıdır.
        generator = torch.Generator().manual_seed(seed)
        idx = torch.randperm(FULL_FEATURE_DIM, generator=generator)[:reduced_dim]
        self.register_buffer("feature_idx", idx.sort().values)

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "PaDiMModel":
        """Omurga her zaman eval modunda kalır (BatchNorm istatistikleri değişmemeli)."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) görüntü -> (B, d, H/4, W/4) gömme haritası (256 girişte 64x64)."""
        x = self.stem(x)
        f1 = self.layer1(x)   # (B,  64, H/4,  W/4)
        f2 = self.layer2(f1)  # (B, 128, H/8,  W/8)
        f3 = self.layer3(f2)  # (B, 256, H/16, W/16)

        size = f1.shape[-2:]
        embedding = torch.cat(
            [
                f1,
                F.interpolate(f2, size=size, mode="nearest"),
                F.interpolate(f3, size=size, mode="nearest"),
            ],
            dim=1,
        )
        return embedding.index_select(1, self.feature_idx)


class GaussianEstimator:
    """Konum başına ortalama ve kovaryansı batch batch (artımlı) biriktirir.

    Tüm gömmeleri bellekte tutmak yerine toplam ve dış çarpım toplamı saklanır;
    böylece eğitim görüntüsü sayısından bağımsız sabit bellek kullanılır.
    Sayısal kararlılık için float64 ile biriktirilir.
    """

    def __init__(self, dim: int, num_positions: int, device: torch.device):
        self.n = 0
        self.sum = torch.zeros(num_positions, dim, dtype=torch.float64, device=device)
        self.sum_outer = torch.zeros(num_positions, dim, dim, dtype=torch.float64, device=device)

    def update(self, embedding: torch.Tensor) -> None:
        """embedding: (B, d, H, W)"""
        x = embedding.flatten(2).permute(2, 0, 1).double()  # (L, B, d)
        self.sum += x.sum(dim=1)
        self.sum_outer += torch.bmm(x.transpose(1, 2), x)   # (L, d, d)
        self.n += x.shape[1]

    def finalize(self, eps: float = COV_EPS) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean (L, d), cov_inv (L, d, d)) döndürür."""
        if self.n < 2:
            raise ValueError("Kovaryans için en az 2 eğitim görüntüsü gerekir.")
        mean = self.sum / self.n
        cov = (self.sum_outer - self.n * mean.unsqueeze(2) * mean.unsqueeze(1)) / (self.n - 1)
        identity = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
        cov = cov + eps * identity
        cov_inv = torch.linalg.inv(cov)
        return mean.float(), cov_inv.float()
