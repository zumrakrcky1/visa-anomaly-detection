"""PatchCore değerlendirme (AUROC, AP, AUPRO, Dice, IoU) ve örnek görselleştirme betiği.

Kullanım:
    python -m methods.patchcore.test
"""

import numpy as np
import torch

from config.config import CATEGORIES, IMAGE_SIZE, PIN_MEMORY, SPLIT_MODE
from common.data_loader import IMAGENET_MEAN, IMAGENET_STD, prepare_category_dataloaders
from common.metrics import evaluate_anomaly_detection, save_metrics_csv
from common.utils import get_device, get_method_dirs, set_seed
from common.visualization import plot_anomaly_sample
from methods.patchcore.anomaly_map import compute_patchcore_anomaly_maps
from methods.patchcore.model import PatchCoreModel
from methods.patchcore.train import PATCHCORE_BATCH_SIZE


def denormalize(image: torch.Tensor) -> np.ndarray:
    """ImageNet normalize edilmiş (3, H, W) tensörü görselleştirme için (H, W, 3) [0, 1]'e çevirir."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def evaluate_category(
    category: str,
    model: PatchCoreModel,
    device: torch.device,
    num_vis: int = 3,
) -> dict:
    """Kaydedilmiş coreset memory bank ile test setini değerlendirir."""
    ckpt_dir, res_dir = get_method_dirs("patchcore")
    model_path = ckpt_dir / f"{category}_patchcore.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"PatchCore memory bank bulunamadı: {model_path}. Önce 'python -m methods.patchcore.train' çalıştırın."
        )
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    memory_bank = ckpt["memory_bank"].to(device)

    loaders = prepare_category_dataloaders(
        category,
        batch_size=PATCHCORE_BATCH_SIZE,
        normalize_imagenet=True,
        augment_train=False,
    )

    # Dice/IoU eşiği yalnızca validation (normal) görüntülerinin haritalarından seçilir.
    val_maps = []
    for images, _ in loaders["val"]:
        emb = model(images.to(device, non_blocking=PIN_MEMORY))
        val_maps.append(compute_patchcore_anomaly_maps(emb, memory_bank, image_size=IMAGE_SIZE)[0])
    val_maps = np.concatenate(val_maps)

    labels, image_scores, gt_masks, anomaly_maps = [], [], [], []
    vis_saved = 0
    for batch in loaders["test"]:
        emb = model(batch["image"].to(device, non_blocking=PIN_MEMORY))
        maps, scores = compute_patchcore_anomaly_maps(emb, memory_bank, image_size=IMAGE_SIZE)

        for i in range(maps.shape[0]):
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
                    title=f"PatchCore | {category} | Sample {vis_saved + 1}",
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
    metrics.update({
        "method": "patchcore",
        "category": category,
        "split": SPLIT_MODE,
        "coreset_size": int(memory_bank.shape[0]),
    })
    print(
        f"[{category}] Image AUROC: {metrics['image_auroc']:.4f} | "
        f"Pixel AUROC: {metrics['pixel_auroc']:.4f} | AUPRO: {metrics['aupro']:.4f} | "
        f"Dice: {metrics['dice']:.4f} | IoU: {metrics['iou']:.4f}"
    )
    return metrics


def main() -> None:
    set_seed()
    device = get_device()
    _, res_dir = get_method_dirs("patchcore")
    model = PatchCoreModel().to(device)

    records = []
    for category in CATEGORIES:
        records.append(evaluate_category(category, model, device))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = save_metrics_csv(records, res_dir / "metrics.csv")
    print("\n=== PatchCore Test Sonuçları ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
