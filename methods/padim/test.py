"""PaDiM değerlendirme (AUROC, Dice, IoU) ve örnek görselleştirme betiği.

Kullanım:
    python -m methods.padim.test
"""

import numpy as np
import torch

from config.config import CATEGORIES, IMAGE_SIZE, PIN_MEMORY, SPLIT_MODE
from common.data_loader import IMAGENET_MEAN, IMAGENET_STD, prepare_category_dataloaders
from common.metrics import evaluate_anomaly_detection, save_metrics_csv
from common.utils import get_device, get_method_dirs, set_seed
from common.visualization import plot_anomaly_sample
from methods.padim.anomaly_map import compute_padim_anomaly_maps
from methods.padim.model import PaDiMModel


def denormalize(image: torch.Tensor) -> np.ndarray:
    """ImageNet normalize edilmiş (3, H, W) tensörü görselleştirme için (H, W, 3) [0, 1]'e çevirir."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def evaluate_category(
    category: str,
    model: PaDiMModel,
    device: torch.device,
    num_vis: int = 3,
) -> dict:
    """Kaydedilmiş Gauss parametreleriyle test setini değerlendirir."""
    ckpt_dir, res_dir = get_method_dirs("padim")
    model_path = ckpt_dir / f"{category}_padim.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"PaDiM parametreleri bulunamadı: {model_path}. Önce 'python -m methods.padim.train' çalıştırın."
        )

    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    if not torch.equal(ckpt["feature_idx"].to(device), model.feature_idx):
        raise RuntimeError("Checkpoint farklı bir kanal seçimiyle oluşturulmuş (seed/REDUCED_DIM değişmiş olabilir).")
    mean = ckpt["mean"].to(device)
    cov_inv = ckpt["cov_inv"].to(device)

    loaders = prepare_category_dataloaders(
        category,
        normalize_imagenet=True,
        augment_train=False,
    )

    # Dice/IoU eşiği yalnızca validation (normal) görüntülerinin haritalarından seçilir.
    val_maps = []
    for images, _ in loaders["val"]:
        embedding = model(images.to(device, non_blocking=PIN_MEMORY))
        val_maps.append(compute_padim_anomaly_maps(embedding, mean, cov_inv, image_size=IMAGE_SIZE)[0])
    val_maps = np.concatenate(val_maps)

    labels, image_scores, gt_masks, anomaly_maps = [], [], [], []
    vis_saved = 0

    for batch in loaders["test"]:
        images = batch["image"].to(device, non_blocking=PIN_MEMORY)
        embedding = model(images)
        maps, scores = compute_padim_anomaly_maps(embedding, mean, cov_inv, image_size=IMAGE_SIZE)

        for i in range(images.size(0)):
            label = int(batch["label"][i].item())
            gt_mask = batch["mask"][i, 0].numpy()
            labels.append(label)
            image_scores.append(float(scores[i]))
            gt_masks.append(gt_mask)
            anomaly_maps.append(maps[i])

            if label == 1 and vis_saved < num_vis:
                plot_anomaly_sample(
                    original_rgb=denormalize(batch["image"][i]),
                    ground_truth=gt_mask,
                    anomaly_map=maps[i],
                    title=f"PaDiM | {category} | Sample {vis_saved + 1}",
                    save_path=res_dir / f"{category}_sample_{vis_saved + 1}.png",
                    show=False,
                )
                vis_saved += 1

    metrics = evaluate_anomaly_detection(
        labels=np.array(labels),
        image_scores=np.array(image_scores),
        gt_masks=np.array(gt_masks),
        anomaly_maps=np.array(anomaly_maps),
        val_maps=val_maps,
    )
    metrics.update({"method": "padim", "category": category, "split": SPLIT_MODE})
    print(
        f"[{category}] Image AUROC: {metrics['image_auroc']:.4f} | "
        f"Pixel AUROC: {metrics['pixel_auroc']:.4f} | AUPRO: {metrics['aupro']:.4f} | "
        f"Dice: {metrics['dice']:.4f} | IoU: {metrics['iou']:.4f}"
    )
    return metrics


def main() -> None:
    set_seed()
    device = get_device()
    _, res_dir = get_method_dirs("padim")
    model = PaDiMModel().to(device)

    records = []
    for category in CATEGORIES:
        records.append(evaluate_category(category, model, device))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = save_metrics_csv(records, res_dir / "metrics.csv")
    print("\n=== PaDiM Test Sonuçları ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
