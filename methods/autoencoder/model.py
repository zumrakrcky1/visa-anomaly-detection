"""Autoencoder model mimarileri: V1 (ConvAutoencoder), V3 (ResUpsampleAutoencoder) ve V4 (FeatureAutoencoder)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ConvAutoencoder(nn.Module):
    """V1 Baseline: 256x256 RGB görüntüler için Convolutional Autoencoder."""

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class _ResidualBlock(nn.Module):
    """Doku ve kenar detayını koruyan temel Residual blok."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ResUpsampleAutoencoder(nn.Module):
    """V3: Residual bloklar + Bilinear Upsample ile keskin, checkerboard'suz Autoencoder."""

    def __init__(self, latent_channels: int = 48):
        super().__init__()

        self.encoder = nn.Sequential(
            # 256 -> 128
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            _ResidualBlock(32),
            # 128 -> 64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            _ResidualBlock(64),
            # 64 -> 32
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            _ResidualBlock(128),
            # Darboğaz sıkıştırma (32x32x48)
            nn.Conv2d(128, latent_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            _ResidualBlock(128),
            # 32 -> 64
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            _ResidualBlock(64),
            # 64 -> 128
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            _ResidualBlock(32),
            # 128 -> 256
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ResNetFeatureExtractor(nn.Module):
    """Dondurulmuş ImageNet ResNet18 katmanlarından çok ölçekli özellik haritası çıkarır."""

    def __init__(self, out_size: tuple[int, int] = (64, 64)):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  # 64 ch, 64x64
        self.layer2 = backbone.layer2  # 128 ch, 32x32
        self.layer3 = backbone.layer3  # 256 ch, 16x16
        self.out_size = out_size
        self.out_channels = 64 + 128 + 256  # 448

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean) / self.std
        x0 = self.stem(x_norm)
        f1 = self.layer1(x0)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)

        f1_r = F.interpolate(f1, size=self.out_size, mode="bilinear", align_corners=False)
        f2_r = F.interpolate(f2, size=self.out_size, mode="bilinear", align_corners=False)
        f3_r = F.interpolate(f3, size=self.out_size, mode="bilinear", align_corners=False)
        return torch.cat([f1_r, f2_r, f3_r], dim=1)


class FeatureAutoencoder(nn.Module):
    """V4 (DFR): Çok ölçekli derin CNN özellik uzayı üzerinde çalışan Autoencoder."""

    def __init__(self, in_channels: int = 448, latent_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, latent_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(latent_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, in_channels, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


class FeatureAutoencoder1x1(nn.Module):
    """Konumdan bağımsız 1x1 Feature Autoencoder (capsules gibi dağınık nesneler için)."""

    def __init__(self, in_channels: int = 448, latent_channels: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, latent_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(latent_channels, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, in_channels, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


def _make_downsample(in_c: int, out_c: int, mode: str) -> nn.Sequential:
    if mode == "stride":
        conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False)
        return nn.Sequential(conv, nn.BatchNorm2d(out_c), nn.LeakyReLU(0.1, inplace=True))
    pool = nn.MaxPool2d(2) if mode == "maxpool" else nn.AvgPool2d(2)
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(0.1, inplace=True),
        pool,
    )


def _make_upsample(in_c: int, out_c: int, mode: str) -> nn.Sequential:
    if mode == "transpose":
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1, inplace=True),
        )
    interp = "bilinear" if mode == "bilinear" else "nearest"
    up = nn.Upsample(scale_factor=2, mode=interp, align_corners=False if interp == "bilinear" else None)
    return nn.Sequential(
        up,
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(0.1, inplace=True),
    )


class SamplingAutoencoder(nn.Module):
    """Pooling / Downsampling / Upsampling karşılaştırması için parametrik Autoencoder."""

    def __init__(self, downsample: str = "stride", upsample: str = "bilinear", latent_channels: int = 48):
        super().__init__()
        self.encoder = nn.Sequential(
            _make_downsample(3, 32, downsample),
            _ResidualBlock(32),
            _make_downsample(32, 64, downsample),
            _ResidualBlock(64),
            _make_downsample(64, 128, downsample),
            _ResidualBlock(128),
            nn.Conv2d(128, latent_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            _ResidualBlock(128),
            _make_upsample(128, 64, upsample),
            _ResidualBlock(64),
            _make_upsample(64, 32, upsample),
            _ResidualBlock(32),
            _make_upsample(32, 16, upsample),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))
