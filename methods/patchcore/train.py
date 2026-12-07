"""PatchCore "eğitimi": normal görüntülerden patch memory bank + greedy coreset.

Kullanım:
    python -m methods.patchcore.train

Not: Ağ ağırlıkları güncellenmez. Yalnızca train bölümündeki normal görüntülerin patch
özellikleri toplanır ve coreset ile küçültülür. Validation bölümü test aşamasında
Dice/IoU eşiğini (yalnızca normal görüntülerden) seçmek için kullanılır.
"""

import time

import torch

from config.config import CATEGORIES, IMAGE_SIZE, PATCHCORE_CORESET_RATIO, PIN_MEMORY, SPLIT_MODE
from common.data_loader import prepare_category_dataloaders
from common.utils import get_device, get_method_dirs, set_seed
from methods.patchcore.model import BACKBONE_NAME, EMBED_DIM, PatchCoreModel, greedy_coreset_indices

# WideResNet50 4 GB GPU'da 32'lik batch'i rahat kaldırmayabilir
PATCHCORE_BATCH_SIZE = 16


def fit_category(
    category: str,
    model: PatchCoreModel,
    device: torch.device,
    coreset_ratio: float = PATCHCORE_CORESET_RATIO,
) -> dict:
    """Tek kategori için coreset memory bank oluşturur ve checkpoint olarak kaydeder."""
    ckpt_dir, _ = get_method_dirs("patchcore")
    loaders = prepare_category_dataloaders(
        category,
        batch_size=PATCHCORE_BATCH_SIZE,
        normalize_imagenet=True,
        augment_train=False,
    )
    print(f"\n[PatchCore] {category} | {loaders['counts']}")

    t0 = time.time()
    # Tam memory bank CPU RAM'de float16 tutulur (ör. pcb1: ~790k patch x 1024 ~ 1.6 GB)
    chunks = []
    feat_hw = None
    for images, _ in loaders["train"]:
        emb = model(images.to(device, non_blocking=PIN_MEMORY))
        feat_hw = tuple(emb.shape[1:3])
        chunks.append(emb.reshape(-1, EMBED_DIM).half().cpu())
    bank = torch.cat(chunks)
    del chunks
    t_extract = time.time() - t0

    idx = greedy_coreset_indices(bank, coreset_ratio, device)
    coreset = bank[idx].float()
    t_total = time.time() - t0

    model_path = ckpt_dir / f"{category}_patchcore.pt"
    torch.save(
        {
            "memory_bank": coreset,
            "feature_hw": feat_hw,
            "image_size": IMAGE_SIZE,
            "backbone": BACKBONE_NAME,
            "coreset_ratio": coreset_ratio,
            "full_bank_size": bank.shape[0],
            "num_train_images": len(loaders["train"].dataset),
            "split": SPLIT_MODE,
        },
        model_path,
    )
    print(
        f"[PatchCore] {category} tamamlandı: {bank.shape[0]} patch -> coreset {coreset.shape[0]} "
        f"(%{coreset_ratio * 100:.0f}) | özellik çıkarımı {t_extract:.1f}s, toplam {t_total:.1f}s | Kayıt: {model_path}"
    )
    return {"category": category, "path": model_path}


def main() -> None:
    set_seed()
    device = get_device()
    model = PatchCoreModel().to(device)
    for category in CATEGORIES:
        fit_category(category, model, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
