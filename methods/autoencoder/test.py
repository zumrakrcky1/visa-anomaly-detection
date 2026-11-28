"""ConvAutoencoder değerlendirme (AUROC, Dice, IoU) ve örnek görselleştirme betiği.

Kullanım:
    python -m methods.autoencoder.test
"""

import numpy as np
import torch

from config.config import CATEGORIES, PIN_MEMORY
from common.data_loader import prepare_category_dataloaders
from common.metrics import evaluate_anomaly_detection, save_metrics_csv
from common.utils import get_device, get_method_dirs, set_seed
from common.visualization import plot_anomaly_sample
from methods.autoencoder.anomaly_map import compute_reconstruction_residual
from methods.autoencoder.model import ConvAutoencoder


def evaluate_category(category: str, device: torch.device, num_vis: int = 3) -> dict:
    """Eğitilmiş ConvAutoencoder modelini test setinde değerlendirir."""
    ckpt_dir, res_dir = get_method_dirs("autoencoder")
    model_path = ckpt_dir / f"{category}_autoencoder.pth"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model ağırlığı bulunamadı: {model_path}. Önce 'python -m methods.autoencoder.train' çalıştırın."
        )

    loaders = prepare_category_dataloaders(category, normalize_imagenet=False)
    test_loader = loaders["test"]

    model = ConvAutoencoder().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    labels, image_scores, gt_masks, anomaly_maps = [], [], [], []
    vis_saved = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device, non_blocking=PIN_MEMORY)
            recons = model(images)

            for i in range(images.size(0)):
                inp_cpu = batch["image"][i]
                rec_cpu = recons[i].cpu()
                label = int(batch["label"][i].item())
                gt_mask = batch["mask"][i, 0].numpy()

                res_map, score = compute_reconstruction_residual(inp_cpu, rec_cpu)
                labels.append(label)
                image_scores.append(score)
                gt_masks.append(gt_mask)
                anomaly_maps.append(res_map)

                if label == 1 and vis_saved < num_vis:
                    orig_rgb = inp_cpu.permute(1, 2, 0).numpy()
                    rec_rgb = rec_cpu.permute(1, 2, 0).numpy()
                    plot_anomaly_sample(
                        original_rgb=orig_rgb,
                        ground_truth=gt_mask,
                        anomaly_map=res_map,
                        reconstruction=rec_rgb,
                        title=f"Autoencoder | {category} | Sample {vis_saved + 1}",
                        save_path=res_dir / f"{category}_sample_{vis_saved + 1}.png",
                        show=False,
                    )
                    vis_saved += 1

    metrics = evaluate_anomaly_detection(
        labels=np.array(labels),
        image_scores=np.array(image_scores),
        gt_masks=np.array(gt_masks),
        anomaly_maps=np.array(anomaly_maps),
    )
    metrics["method"] = "autoencoder"
    metrics["category"] = category
    print(
        f"[{category}] Image AUROC: {metrics['image_auroc']:.4f} | "
        f"Pixel AUROC: {metrics['pixel_auroc']:.4f} | "
        f"Dice: {metrics['dice']:.4f} | IoU: {metrics['iou']:.4f}"
    )
    return metrics


def main() -> None:
    set_seed()
    device = get_device()
    _, res_dir = get_method_dirs("autoencoder")

    records = [evaluate_category(cat, device) for cat in CATEGORIES]
    df = save_metrics_csv(records, res_dir / "metrics.csv")
    print("\n=== Autoencoder Test Sonuçları ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
