"""Autoencoder eğitim betiği (V1, V3 ResUpsampleAutoencoder ve V4 FeatureAutoencoder).

Kullanım:
    python -m methods.autoencoder.train --version v3
    python -m methods.autoencoder.train --version v4
    python -m methods.autoencoder.train --version all
"""

import argparse
import copy
import gc
import time
from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config.config import AE_BATCH_SIZE, CATEGORIES, IMAGE_SIZE, LEARNING_RATE, NUM_EPOCHS, PATIENCE, PIN_MEMORY
from common.dataset import get_category_split
from common.utils import get_device, get_method_dirs, set_seed
from common.visualization import plot_training_curves
from methods.autoencoder.losses import CombinedReconstructionLoss
from methods.autoencoder.model import ConvAutoencoder, FeatureAutoencoder, ResNetFeatureExtractor, ResUpsampleAutoencoder


class CachedNormalTensorDataset(Dataset):
    """256x256 normal görüntüleri bir kez RAM'e alıp GPU eğitimini hızlandırır."""

    def __init__(self, image_paths: list[str], image_size: int = IMAGE_SIZE, augment: bool = False):
        self.augment = augment
        tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        self.tensors = [tf(Image.open(p).convert("RGB")) for p in image_paths]

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.tensors[idx]
        if self.augment:
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[1])
        return img, img


def _build_cached_loaders(category: str, batch_size: int = AE_BATCH_SIZE) -> tuple[DataLoader, DataLoader]:
    # Tüm yöntemlerle aynı bölme (config.SPLIT_MODE); test görüntüleri burada hiç yüklenmez.
    train_paths, val_paths, _ = get_category_split(category)
    train_ds = CachedNormalTensorDataset(train_paths, image_size=IMAGE_SIZE, augment=True)
    val_ds = CachedNormalTensorDataset(val_paths, image_size=IMAGE_SIZE, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=PIN_MEMORY)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=PIN_MEMORY)
    return train_loader, val_loader


def _corrupt_denoising_batch(x: torch.Tensor, noise_std: float = 0.08, num_blocks: int = 4, block_size: int = 24) -> torch.Tensor:
    """V5 Denoising AE için girişe Gaussian gürültü ve rastgele blok maskeleme uygular."""
    noisy = (x + noise_std * torch.randn_like(x)).clamp(0.0, 1.0)
    b, _, h, w = noisy.shape
    for i in range(b):
        for _ in range(num_blocks):
            top = int(torch.randint(0, max(1, h - block_size + 1), (1,)).item())
            left = int(torch.randint(0, max(1, w - block_size + 1), (1,)).item())
            noisy[i, :, top:top + block_size, left:left + block_size] = 0.5
    return noisy


def _train_pixel_autoencoder(
    category: str,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    ckpt_path: Path,
    loss_plot_path: Path,
    title: str,
    num_epochs: int,
    patience: int,
    denoise_std: float = 0.0,
    use_block_mask: bool = False,
) -> tuple[nn.Module, list[float], list[float]]:
    best_val_loss = float("inf")
    patience_counter = 0
    train_losses, val_losses = [], []
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(num_epochs):
        t0 = time.time()
        model.train()
        running_train = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=PIN_MEMORY)
            y = y.to(device, non_blocking=PIN_MEMORY)
            if use_block_mask:
                x_in = _corrupt_denoising_batch(x, noise_std=denoise_std)
            elif denoise_std > 0:
                x_in = (x + denoise_std * torch.randn_like(x)).clamp(0.0, 1.0)
            else:
                x_in = x

            optimizer.zero_grad()
            pred = model(x_in)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            running_train += loss.item() * x.size(0)

        if scheduler is not None:
            scheduler.step()

        epoch_train = running_train / len(train_loader.dataset)

        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=PIN_MEMORY)
                y = y.to(device, non_blocking=PIN_MEMORY)
                pred = model(x)
                running_val += criterion(pred, y).item() * x.size(0)

        epoch_val = running_val / len(val_loader.dataset)
        train_losses.append(epoch_train)
        val_losses.append(epoch_val)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}] Train: {epoch_train:.6f} | Val: {epoch_val:.6f} ({time.time() - t0:.2f}s)", flush=True)

        if epoch_val < best_val_loss:
            best_val_loss = epoch_val
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, ckpt_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping @ epoch {epoch + 1} (Best Val: {best_val_loss:.6f})", flush=True)
                break

    model.load_state_dict(best_weights)
    plot_training_curves(train_losses, val_losses, title=title, save_path=loss_plot_path, show=False)
    print(f"Tamamlandı -> Best Val: {best_val_loss:.6f} | Kayıt: {ckpt_path}", flush=True)
    return model, train_losses, val_losses


def train_v1(category: str, device: torch.device) -> None:
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    train_loader, val_loader = _build_cached_loaders(category)
    print(f"\n=== [V1 ConvAutoencoder] {category.upper()} ===")
    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    _train_pixel_autoencoder(
        category=category,
        model=model,
        criterion=nn.MSELoss(),
        optimizer=optimizer,
        scheduler=None,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        ckpt_path=ckpt_dir / f"{category}_autoencoder.pth",
        loss_plot_path=res_dir / f"{category}_loss.png",
        title=f"{category.capitalize()} ConvAutoencoder (V1)",
        num_epochs=NUM_EPOCHS,
        patience=PATIENCE,
        denoise_std=0.0,
    )


def train_v3(category: str, device: torch.device, num_epochs: int = 80) -> None:
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    train_loader, val_loader = _build_cached_loaders(category)
    print(f"\n=== [V3 ResUpsampleAutoencoder + L1/SSIM] {category.upper()} ===")
    model = ResUpsampleAutoencoder(latent_channels=48).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = CombinedReconstructionLoss(l1_weight=0.5, mse_weight=0.1, ssim_weight=0.4)
    _train_pixel_autoencoder(
        category=category,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        ckpt_path=ckpt_dir / f"{category}_res_autoencoder.pth",
        loss_plot_path=res_dir / f"{category}_v3_loss.png",
        title=f"{category.capitalize()} ResUpsampleAutoencoder (V3)",
        num_epochs=num_epochs,
        patience=20,
        denoise_std=0.03,
    )


def train_v4(category: str, device: torch.device, num_epochs: int = 60) -> None:
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    train_loader, val_loader = _build_cached_loaders(category)
    print(f"\n=== [V4 FeatureAutoencoder (DFR)] {category.upper()} ===")

    extractor = ResNetFeatureExtractor(out_size=(64, 64)).to(device)
    model = FeatureAutoencoder(in_channels=extractor.out_channels, latent_channels=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    def feat_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = F.mse_loss(pred, target)
        cos = (1.0 - F.cosine_similarity(pred, target, dim=1)).mean()
        return mse + 0.5 * cos

    best_val_loss = float("inf")
    patience_counter = 0
    train_losses, val_losses = [], []
    best_weights = copy.deepcopy(model.state_dict())
    ckpt_path = ckpt_dir / f"{category}_feat_autoencoder.pth"

    for epoch in range(num_epochs):
        t0 = time.time()
        model.train()
        running_train = 0.0
        for x, _ in train_loader:
            x = x.to(device, non_blocking=PIN_MEMORY)
            with torch.no_grad():
                feats = extractor(x)
            optimizer.zero_grad()
            pred = model(feats)
            loss = feat_loss(pred, feats)
            loss.backward()
            optimizer.step()
            running_train += loss.item() * x.size(0)

        scheduler.step()
        epoch_train = running_train / len(train_loader.dataset)

        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(device, non_blocking=PIN_MEMORY)
                feats = extractor(x)
                pred = model(feats)
                running_val += feat_loss(pred, feats).item() * x.size(0)

        epoch_val = running_val / len(val_loader.dataset)
        train_losses.append(epoch_train)
        val_losses.append(epoch_val)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}] Train: {epoch_train:.6f} | Val: {epoch_val:.6f} ({time.time() - t0:.2f}s)")

        if epoch_val < best_val_loss:
            best_val_loss = epoch_val
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, ckpt_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 15:
                print(f"Early stopping @ epoch {epoch + 1} (Best Val: {best_val_loss:.6f})")
                break

    model.load_state_dict(best_weights)
    plot_training_curves(
        train_losses,
        val_losses,
        title=f"{category.capitalize()} FeatureAutoencoder (V4)",
        save_path=res_dir / f"{category}_v4_loss.png",
        show=False,
    )
    print(f"Tamamlandı -> Best Val: {best_val_loss:.6f} | Kayıt: {ckpt_path}")


def train_v5(category: str, device: torch.device, num_epochs: int = 60) -> None:
    """V5 Denoising Autoencoder: V3 ile aynı mimari ve loss, girişte gürültü + blok maskeleme."""
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    train_loader, val_loader = _build_cached_loaders(category)
    print(f"\n=== [V5 Denoising Autoencoder (Noise+BlockMask)] {category.upper()} ===")
    model = ResUpsampleAutoencoder(latent_channels=48).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = CombinedReconstructionLoss(l1_weight=0.5, mse_weight=0.1, ssim_weight=0.4)
    _train_pixel_autoencoder(
        category=category,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        ckpt_path=ckpt_dir / f"{category}_v5_denoising.pth",
        loss_plot_path=res_dir / f"{category}_v5_loss.png",
        title=f"{category.capitalize()} Denoising Autoencoder (V5)",
        num_epochs=num_epochs,
        patience=20,
        denoise_std=0.08,
        use_block_mask=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoencoder eğitim versiyonları")
    parser.add_argument("--version", choices=["v1", "v3", "v4", "v5", "all"], default="v3")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    trainers = {"v1": train_v1, "v3": train_v3, "v4": train_v4, "v5": train_v5}
    for category in CATEGORIES:
        for version, train_fn in trainers.items():
            if args.version not in (version, "all"):
                continue
            train_fn(category, device)
            # Önceki modelin önbellekte tutulan GPU belleğini bırak; aksi halde sonraki
            # sürüm 4 GB'ı aşıp sistem RAM'ine taşar ve eğitim çok yavaşlar.
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
