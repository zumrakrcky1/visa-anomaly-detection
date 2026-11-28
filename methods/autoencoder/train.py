"""ConvAutoencoder eğitim betiği.

Kullanım:
    python -m methods.autoencoder.train
"""

import copy
import time

import torch
import torch.nn as nn

from config.config import CATEGORIES, LEARNING_RATE, NUM_EPOCHS, PATIENCE, PIN_MEMORY
from common.data_loader import prepare_category_dataloaders
from common.utils import get_device, get_method_dirs, set_seed
from common.visualization import plot_training_curves
from methods.autoencoder.model import ConvAutoencoder


def train_category(category: str, device: torch.device) -> tuple[ConvAutoencoder, list[float], list[float]]:
    """Tek bir VisA kategorisi için ConvAutoencoder eğitir ve en iyi ağırlığı kaydeder."""
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    loaders = prepare_category_dataloaders(category, normalize_imagenet=False)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    print(f"\n{'=' * 60}")
    print(f"{category.upper()} AUTOENCODER EĞİTİMİ | {loaders['counts']}")
    print(f"{'=' * 60}")

    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0
    train_losses: list[float] = []
    val_losses: list[float] = []
    best_weights = copy.deepcopy(model.state_dict())
    model_path = ckpt_dir / f"{category}_autoencoder.pth"

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()

        model.train()
        running_train_loss = 0.0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=PIN_MEMORY)
            targets = targets.to(device, non_blocking=PIN_MEMORY)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)

        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, non_blocking=PIN_MEMORY)
                targets = targets.to(device, non_blocking=PIN_MEMORY)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_val_loss += loss.item() * inputs.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Train: {epoch_train_loss:.6f} | Val: {epoch_val_loss:.6f} ({elapsed:.2f}s)"
        )

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, model_path)
            patience_counter = 0
            print("  -> En iyi model kaydedildi.")
        else:
            patience_counter += 1
            print(f"  -> Validation iyileşmedi ({patience_counter}/{PATIENCE})")

        if patience_counter >= PATIENCE:
            print("Early stopping uygulandı.")
            break

    model.load_state_dict(best_weights)
    plot_training_curves(
        train_losses,
        val_losses,
        title=f"{category.capitalize()} ConvAutoencoder Training",
        save_path=res_dir / f"{category}_loss.png",
        show=False,
    )
    print(f"Tamamlandı -> En iyi Val Loss: {best_val_loss:.6f} | Kayıt: {model_path}")
    return model, train_losses, val_losses


def main() -> None:
    set_seed()
    device = get_device()
    for category in CATEGORIES:
        train_category(category, device)


if __name__ == "__main__":
    main()
