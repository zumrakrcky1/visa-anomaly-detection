"""Çizgi grafikli iki slaytı (ae-kayip, sonuc-roc) veriden yeniden üretir.

Kullanım (depo kökünden):
    python -m make_roc_curves        # önce ROC verisi (results/comparison/official/roc_curves.json)
    python sunum/grafikler.py        # sunum/slaytlar/ae-kayip.html ve sonuc-roc.html

Kayıp verisi logs/autoencoder.log'dan okunur (eğitim her 10 epoch'ta bir yazdırıyor).
Grafikler satır içi SVG'dir; renkler stil.css ile aynı.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
SLAYTLAR = Path(__file__).resolve().parent / "slaytlar"
KATEGORILER = ["capsules", "pipe_fryum", "pcb1"]
RENK = {"autoencoder": "#3274A1", "padim": "#E1812C", "patchcore": "#3A923A"}
KISA = {"autoencoder": "AE", "padim": "PaDiM", "patchcore": "PatchCore"}
LACIVERT, GRI, CIZGI, VURGU = "#14213D", "#5B6473", "#D5CFC2", "#B4501A"

# Panel geometrisi (SVG koordinatları)
W, H = 528, 450
X0, X1, Y0, Y1 = 92, 512, 14, 372


def virgul(v: float, basamak: int = 2) -> str:
    return f"{v:.{basamak}f}".replace(".", ",")


def eksenler(xt: list[tuple[float, str]], yt: list[tuple[float, str]], xlabel: str, ylabel: str,
             sx, sy) -> list[str]:
    p = []
    for v, t in yt:
        y = sy(v)
        p.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}" stroke="{CIZGI}" stroke-width="1.5"/>')
        p.append(f'<text x="{X0 - 12}" y="{y + 8:.1f}" text-anchor="end" font-size="24" fill="{GRI}">{t}</text>')
    for v, t in xt:
        x = sx(v)
        p.append(f'<text x="{x:.1f}" y="{Y1 + 34}" text-anchor="middle" font-size="24" fill="{GRI}">{t}</text>')
    p.append(f'<line x1="{X0}" y1="{Y1}" x2="{X1}" y2="{Y1}" stroke="{LACIVERT}" stroke-width="2"/>')
    p.append(f'<line x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y1}" stroke="{LACIVERT}" stroke-width="2"/>')
    p.append(f'<text x="{(X0 + X1) / 2:.0f}" y="{H - 4}" text-anchor="middle" font-size="24" fill="{LACIVERT}">{xlabel}</text>')
    p.append(f'<text transform="translate(24 {(Y0 + Y1) / 2:.0f}) rotate(-90)" text-anchor="middle" '
             f'font-size="24" fill="{LACIVERT}">{ylabel}</text>')
    return p


def svg(etiket: str, govde: list[str]) -> str:
    return (f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="{etiket}" '
            f'font-family="Inter, Arial, sans-serif">' + "".join(govde) + "</svg>")


def cizgi(xs, ys, sx, sy, renk: str, kesikli: bool = False, kalinlik: int = 4) -> str:
    pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
    dash = ' stroke-dasharray="12 9"' if kesikli else ""
    return (f'<polyline points="{pts}" fill="none" stroke="{renk}" stroke-width="{kalinlik}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash}/>')


# ---------------------------------------------------------------- kayıp eğrileri
def kayip_verisi() -> dict[str, dict[str, list[float]]]:
    metin = (KOK / "logs" / "autoencoder.log").read_text(encoding="utf-8", errors="replace")
    veri = {}
    for blok in re.split(r"^=== ", metin, flags=re.M):
        m = re.match(r"\[V4 FeatureAutoencoder[^\]]*\] (\w+) ===", blok)
        if not m:
            continue
        sat = re.findall(r"Epoch \[(\d+)/\d+\] Train: ([\d.]+) \| Val: ([\d.]+)", blok)
        veri[m.group(1).lower()] = {
            "epoch": [int(e) for e, _, _ in sat],
            "train": [float(t) for _, t, _ in sat],
            "val": [float(v) for _, _, v in sat],
        }
    eksik = set(KATEGORILER) - set(veri)
    if eksik:
        raise SystemExit(f"Günlükte V4 kaydı yok: {eksik}")
    return veri


def kayip_slayti() -> str:
    veri = kayip_verisi()
    ymax = 0.24
    sx = lambda e: X0 + (e - 0) / 60 * (X1 - X0)  # noqa: E731
    sy = lambda v: Y1 - v / ymax * (Y1 - Y0)  # noqa: E731
    paneller = []
    for kat in KATEGORILER:
        d = veri[kat]
        g = eksenler([(1, "1"), (20, "20"), (40, "40"), (60, "60")],
                     [(0, "0"), (0.1, "0,10"), (0.2, "0,20")], "Epoch", "Kayıp", sx, sy)
        g.append(cizgi(d["epoch"], d["train"], sx, sy, "#3274A1"))
        g.append(cizgi(d["epoch"], d["val"], sx, sy, VURGU, kesikli=True))
        for e, t in zip(d["epoch"], d["train"]):
            g.append(f'<circle cx="{sx(e):.1f}" cy="{sy(t):.1f}" r="6" fill="#3274A1"/>')
        son = (f'son: eğitim {virgul(d["train"][-1], 3)} · doğrulama {virgul(d["val"][-1], 3)}')
        paneller.append(
            f'<div class="grp" style="gap:8px;">{svg(f"{kat}: V4 eğitim ve doğrulama kaybı, epoch 1-60", g)}'
            f'<p class="glabel">{kat}</p><p class="note">{son}</p></div>')
    # Altta üç açıklama kartı olduğu için grafikler küçültülerek gösterilir (viewBox aynı kalır).
    grafikler = "".join(paneller).replace(f'width="{W}" height="{H}"', 'width="400" height="341"')
    return f"""<section id="ae-kayip" style="gap:28px;">
<div class="head">
<p class="eyebrow">AUTOENCODER V4 · EĞİTİM VE DOĞRULAMA EĞRİLERİ</p>
<h2>Eğitim ve doğrulama kaybı birlikte düştü</h2>
</div>
<div class="legend">
<div class="litem"><div class="sw ae"></div><p>Eğitim kaybı (normal görüntüler)</p></div>
<div class="litem"><div class="sw" style="background:{VURGU};"></div><p>Doğrulama kaybı (ayrılmış %15 normal, kesikli)</p></div>
</div>
<div class="chart" style="gap:100px;align-items:flex-start;justify-content:center;">
{grafikler}
</div>
<div class="cards" style="gap:28px;">
<div class="card" style="padding:22px 28px;gap:8px;"><h3 style="font-size:28px;">1. Hızlı düşüş, sonra yatay</h3><p style="font-size:22px;">İlk 10 epoch'ta iki kayıp hızla düşüyor; 20–60. epoch'larda yataylaşıp kararlı hâle geliyor.</p></div>
<div class="card" style="padding:22px 28px;gap:8px;"><h3 style="font-size:28px;">2. Birlikte düşme = genelleme</h3><p style="font-size:22px;">Doğrulama kaybı eğitim kaybıyla birlikte düşüp onunla çakışıyor; model normal veriyi ezberlemiyor (overfitting yok).</p></div>
<div class="card" style="padding:22px 28px;gap:8px;border-left:8px solid {VURGU};"><h3 style="font-size:28px;">3. En iyi ağırlık, erken durdurma</h3><p style="font-size:22px;">En düşük doğrulama kaybını veren ağırlık saklanıyor; 15 epoch iyileşme olmazsa eğitim durur. V4'te 60 epoch'un tamamı sürdü.</p></div>
</div>
<div class="foot"><p>VisA Anomali Tespiti · Kayıp her 10 epoch'ta bir kaydedildi (logs/autoencoder.log)</p><p class="pnum"></p></div>
</section>
"""


# ---------------------------------------------------------------- ROC eğrileri
def roc_slayti() -> str:
    yol = KOK / "results" / "comparison" / "official" / "roc_curves.json"
    if not yol.exists():
        raise SystemExit(f"{yol} yok; önce 'python -m make_roc_curves' çalıştırın.")
    egri = json.loads(yol.read_text(encoding="utf-8"))["curves"]
    sx = lambda v: X0 + v * (X1 - X0)  # noqa: E731
    sy = lambda v: Y1 - v * (Y1 - Y0)  # noqa: E731
    paneller = []
    for kat in KATEGORILER:
        g = eksenler([(0, "0"), (0.5, "0,5"), (1, "1")], [(0, "0"), (0.5, "0,5"), (1, "1")],
                     "Yanlış alarm oranı", "Yakalama oranı", sx, sy)
        g.append(f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" stroke="{GRI}" '
                 f'stroke-width="2" stroke-dasharray="8 8"/>')
        for yontem in ["padim", "autoencoder", "patchcore"]:
            c = egri[kat][yontem]
            g.append(cizgi(c["fpr"], c["tpr"], sx, sy, RENK[yontem]))
        degerler = " · ".join(
            f'<span style="color:{RENK[y] if y != "padim" else "#A8561A"};font-weight:600;">'
            f'{KISA[y]} {virgul(egri[kat][y]["auroc"])}</span>'
            for y in ["autoencoder", "padim", "patchcore"])
        paneller.append(
            f'<div class="grp" style="gap:8px;">{svg(f"{kat}: üç yöntemin ROC eğrisi", g)}'
            f'<p class="glabel">{kat}</p><p class="note">{degerler}</p></div>')
    return f"""<section id="sonuc-roc">
<div class="head">
<p class="eyebrow">SONUÇ 1 · ROC EĞRİLERİ (TÜM EŞİKLER BİR ARADA)</p>
<h2>Sol üst köşeye yaklaşan eğri daha iyi</h2>
</div>
<div class="legend">
<div class="litem"><div class="sw ae"></div><p>Autoencoder (V4)</p></div>
<div class="litem"><div class="sw padim"></div><p>PaDiM</p></div>
<div class="litem"><div class="sw pc"></div><p>PatchCore</p></div>
<p class="note" style="margin-left:24px;">Kesikli çapraz = yazı tura · sayı = eğrinin altındaki alan (AUROC)</p>
</div>
<div class="chart" style="gap:40px;align-items:flex-start;">
{"".join(paneller)}
</div>
<div class="foot"><p>VisA Anomali Tespiti · Görüntü düzeyi, resmî test bölmesi</p><p class="pnum"></p></div>
</section>
"""


def main() -> None:
    for ad, html in [("ae-kayip", kayip_slayti()), ("sonuc-roc", roc_slayti())]:
        hedef = SLAYTLAR / f"{ad}.html"
        hedef.write_text(html, encoding="utf-8", newline="\n")
        print(f"{hedef.name}: {len(html.encode('utf-8')) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
