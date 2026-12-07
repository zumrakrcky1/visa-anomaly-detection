"""Üç yöntemin (Autoencoder, PaDiM, PatchCore) sonuçlarını tek tablo ve grafikte birleştirir.

Kullanım (her yöntemin test betiği çalıştırıldıktan sonra):
    python -m compare_methods

Çıktılar results/comparison/<SPLIT_MODE>/ altına yazılır:
    comparison.csv          -> tüm kategoriler + yöntem başına ortalama
    comparison.md           -> rapora yapıştırılabilir Markdown tabloları
    comparison_<metrik>.png -> kategori bazlı çubuk grafikler
"""

import pandas as pd

from config.config import CATEGORIES, RESULTS_DIR, SPLIT_MODE
from common.utils import ensure_dir
from common.visualization import plot_method_comparison

METHODS = ["autoencoder", "padim", "patchcore"]
METHOD_LABELS = {"autoencoder": "Autoencoder", "padim": "PaDiM", "patchcore": "PatchCore"}
METRICS = ["image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro", "dice", "iou", "dice_oracle", "iou_oracle"]
METRIC_LABELS = {
    "image_auroc": "Image AUROC",
    "image_ap": "Image AP",
    "pixel_auroc": "Pixel AUROC",
    "pixel_ap": "Pixel AP",
    "aupro": "AUPRO (FPR≤0.3)",
    "dice": "Dice",
    "iou": "IoU",
    "dice_oracle": "Dice (oracle)",
    "iou_oracle": "IoU (oracle)",
}


def load_results(split_mode: str = SPLIT_MODE) -> pd.DataFrame:
    frames = []
    for method in METHODS:
        path = RESULTS_DIR / method / split_mode / "metrics.csv"
        if not path.exists():
            print(f"[UYARI] {method} sonucu yok: {path} (önce 'python -m methods.{method}.test')")
            continue
        df = pd.read_csv(path)
        df["method"] = METHOD_LABELS[method]
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"Hiç sonuç bulunamadı ({RESULTS_DIR}/*/{split_mode}/metrics.csv).")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["category"].isin(CATEGORIES)]
    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        raise ValueError(f"Eski formatta sonuç var (eksik sütunlar: {missing}); test betiklerini yeniden çalıştırın.")
    return df


def build_table(df: pd.DataFrame) -> pd.DataFrame:
    """Kategori satırları + yöntem başına 'mean' satırı."""
    per_cat = df[["method", "category", *METRICS]]
    mean = per_cat.groupby("method", sort=False)[METRICS].mean().reset_index()
    mean["category"] = "mean"
    order = {c: i for i, c in enumerate([*CATEGORIES, "mean"])}
    table = pd.concat([per_cat, mean], ignore_index=True)
    table["_o"] = table["category"].map(order)
    return table.sort_values(["_o", "method"]).drop(columns="_o").reset_index(drop=True)


def to_markdown(table: pd.DataFrame, split_mode: str) -> str:
    lines = [f"# Yöntem Karşılaştırması ({split_mode} bölme)", ""]
    for metric in METRICS:
        pivot = table.pivot(index="method", columns="category", values=metric)
        pivot = pivot[[c for c in [*CATEGORIES, "mean"] if c in pivot.columns]]
        lines.append(f"## {METRIC_LABELS[metric]}")
        lines.append("")
        lines.append("| Yöntem | " + " | ".join(pivot.columns) + " |")
        lines.append("|---|" + "---:|" * len(pivot.columns))
        for method, row in pivot.iterrows():
            best = table[table["category"].isin(pivot.columns)].groupby("category")[metric].max()
            cells = []
            for cat in pivot.columns:
                v = row[cat]
                cell = f"{v:.3f}"
                cells.append(f"**{cell}**" if abs(v - best[cat]) < 1e-12 else cell)
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append(
        "Dice/IoU eşiği validation setindeki normal görüntülerin piksel skorlarının %99 yüzdeliğidir "
        "(test bilgisi kullanılmaz). 'oracle' sütunlarında eşik test maskelerinden (tüm test piksellerinde "
        "F1'i en yüksek yapan değer) seçilmiştir; test bilgisi kullandığı için yalnızca bilgi amaçlıdır."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    out_dir = ensure_dir(RESULTS_DIR / "comparison" / SPLIT_MODE)
    df = load_results()
    table = build_table(df)
    table.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison.md").write_text(to_markdown(table, SPLIT_MODE), encoding="utf-8")
    for metric in ["image_auroc", "pixel_auroc", "pixel_ap", "aupro", "dice"]:
        plot_method_comparison(df, metric_col=metric, save_path=out_dir / f"comparison_{metric}.png", show=False)

    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    print(f"\nKaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
