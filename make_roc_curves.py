"""Üç yöntemin (Autoencoder V4, PaDiM, PatchCore) görüntü düzeyi ROC eğrilerini üretir.

Kayıtlı checkpoint'leri kullanır, eğitim yapmaz. Her yöntemin test betiğiyle aynı skor
fonksiyonunu çağırır; hesaplanan AUROC, metrics.csv'deki değerle karşılaştırılarak doğrulanır.

Kullanım:
    python -m make_roc_curves

Çıktılar results/comparison/<SPLIT_MODE>/ altına yazılır:
    roc_curves.json -> kategori/yöntem başına FPR, TPR noktaları ve AUROC
    roc_curves.png  -> kategori başına bir panel, her panelde üç yöntem
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from config.config import CATEGORIES, IMAGE_SIZE, PIN_MEMORY, RESULTS_DIR, SPLIT_MODE
from common.data_loader import prepare_category_dataloaders
from common.utils import ensure_dir, get_device, get_method_dirs, set_seed
from methods.autoencoder.model import FeatureAutoencoder, ResNetFeatureExtractor
from methods.autoencoder.test import V4_DEFAULT_PARAMS, _feature_score_fn, _load
from methods.padim.anomaly_map import compute_padim_anomaly_maps
from methods.padim.model import PaDiMModel
from methods.patchcore.anomaly_map import compute_patchcore_anomaly_maps
from methods.patchcore.model import PatchCoreModel
from methods.patchcore.train import PATCHCORE_BATCH_SIZE

METHOD_LABELS = {"autoencoder": "Autoencoder", "padim": "PaDiM", "patchcore": "PatchCore"}


def _collect(loader, score_batch) -> tuple[np.ndarray, np.ndarray]:
    labels, scores = [], []
    with torch.no_grad():
        for batch in loader:
            labels.append(batch["label"].numpy())
            scores.extend(score_batch(batch["image"]))
    return np.concatenate(labels), np.asarray(scores, dtype=float)


def autoencoder_scores(category: str, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    ckpt_dir, _ = get_method_dirs("autoencoder")
    extractor = ResNetFeatureExtractor(out_size=(64, 64)).to(device)
    model = _load(FeatureAutoencoder(in_channels=extractor.out_channels, latent_channels=64),
                  ckpt_dir / f"{category}_feat_autoencoder.pth", device)
    fn = _feature_score_fn(model, extractor, device, V4_DEFAULT_PARAMS)
    loaders = prepare_category_dataloaders(category, normalize_imagenet=False, augment_train=False)
    return _collect(loaders["test"], lambda x: fn(x)[1])


def padim_scores(category: str, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    ckpt_dir, _ = get_method_dirs("padim")
    model = PaDiMModel().to(device)
    ckpt = torch.load(ckpt_dir / f"{category}_padim.pt", map_location=device, weights_only=True)
    if not torch.equal(ckpt["feature_idx"].to(device), model.feature_idx):
        raise RuntimeError("PaDiM checkpoint'i farklı bir kanal seçimiyle oluşturulmuş.")
    mean, cov_inv = ckpt["mean"].to(device), ckpt["cov_inv"].to(device)
    loaders = prepare_category_dataloaders(category, normalize_imagenet=True, augment_train=False)

    def score(x):
        emb = model(x.to(device, non_blocking=PIN_MEMORY))
        return [float(s) for s in compute_padim_anomaly_maps(emb, mean, cov_inv, image_size=IMAGE_SIZE)[1]]
    return _collect(loaders["test"], score)


def patchcore_scores(category: str, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    ckpt_dir, _ = get_method_dirs("patchcore")
    model = PatchCoreModel().to(device)
    ckpt = torch.load(ckpt_dir / f"{category}_patchcore.pt", map_location="cpu", weights_only=True)
    bank = ckpt["memory_bank"].to(device)
    loaders = prepare_category_dataloaders(category, batch_size=PATCHCORE_BATCH_SIZE,
                                           normalize_imagenet=True, augment_train=False)

    def score(x):
        emb = model(x.to(device, non_blocking=PIN_MEMORY))
        return [float(s) for s in compute_patchcore_anomaly_maps(emb, bank, image_size=IMAGE_SIZE)[1]]
    return _collect(loaders["test"], score)


SCORERS = {"autoencoder": autoencoder_scores, "padim": padim_scores, "patchcore": patchcore_scores}


def expected_auroc(method: str, category: str) -> float | None:
    path = RESULTS_DIR / method / SPLIT_MODE / "metrics.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if method == "autoencoder":
        df = df[df["variant"] == "V4_FeatureAE"]
    row = df[df["category"] == category]
    return float(row["image_auroc"].iloc[0]) if len(row) else None


def main() -> None:
    set_seed()
    device = get_device()
    out_dir = ensure_dir(RESULTS_DIR / "comparison" / SPLIT_MODE)
    result: dict = {"split": SPLIT_MODE, "curves": {}}

    for category in CATEGORIES:
        result["curves"][category] = {}
        for method, scorer in SCORERS.items():
            labels, scores = scorer(category, device)
            fpr, tpr, _ = roc_curve(labels, scores)
            auc = float(roc_auc_score(labels, scores))
            ref = expected_auroc(method, category)
            status = "eşleşiyor" if ref is not None and abs(ref - auc) < 1e-3 else f"FARKLI (csv: {ref})"
            print(f"[{category}] {METHOD_LABELS[method]:<11} AUROC {auc:.4f} | n={len(labels)} "
                  f"(kusurlu {int(labels.sum())}) | metrics.csv ile {status}")
            result["curves"][category][method] = {
                "auroc": auc,
                "n_normal": int((labels == 0).sum()),
                "n_anomaly": int(labels.sum()),
                "fpr": [round(float(v), 5) for v in fpr],
                "tpr": [round(float(v), 5) for v in tpr],
            }
            if device.type == "cuda":
                torch.cuda.empty_cache()

    (out_dir / "roc_curves.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(5 * len(CATEGORIES), 5))
    for ax, category in zip(np.atleast_1d(axes), CATEGORIES):
        for method, c in result["curves"][category].items():
            ax.plot(c["fpr"], c["tpr"], label=f"{METHOD_LABELS[method]} ({c['auroc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(category)
        ax.set_xlabel("Yanlış alarm oranı (FPR)")
        ax.set_ylabel("Yakalama oranı (TPR)")
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=150)
    print(f"Kaydedildi: {out_dir / 'roc_curves.json'} ve roc_curves.png")


if __name__ == "__main__":
    main()
