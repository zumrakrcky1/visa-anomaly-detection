"""Sunum rehberini (her slayt için görüntü + anlatım + gelebilecek soru) PDF olarak üretir.

Kullanım (depo kökünden):
    python sunum/rehber/rehber_olustur.py   # sunum/cikti/VisA_Sunum_Rehberi.pdf

Anlatım metinleri: sunum/rehber/notlar.json
Sorular ve terimler sözlüğü: sunum/rehber/sorular.py
Edge veya Chrome gerekir (slayt görüntüleri ve PDF için).
"""
from __future__ import annotations

import base64
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REHBER = Path(__file__).resolve().parent
SUNUM = REHBER.parent
sys.path.insert(0, str(SUNUM))
sys.path.insert(0, str(REHBER))

import olustur  # noqa: E402  (sunum/olustur.py)
from sorular import EK_QA, GLOSSARY, QA  # noqa: E402

# Bölümler slayt kimliğiyle tanımlı; numaralar sunum.json sırasından hesaplanır.
BOLUM_BASLARI = {"cover": "Giriş", "fikir": "Ortak fikir ve ölçüm", "yontem-ae": "Autoencoder ve sorunları",
                 "yontem-padim": "PaDiM ve sorunları", "yontem-patchcore": "PatchCore ve sorunları",
                 "sonuc-tespit": "Sonuçlar", "ae-yolculuk": "Autoencoder geliştirme süreci",
                 "karsilastirma": "Kıyaslama", "sonuc-ozet": "Kapanış"}

CSS = """
@page { size: A4; margin: 14mm 15mm; }
body { font-family: 'Inter', Arial, sans-serif; color: #2D3748; margin: 0; }
.page { page-break-after: always; }
.page:last-child { page-break-after: auto; }
h1, h2 { font-family: 'Space Grotesk', Arial, sans-serif; color: #14213D; margin: 0; }
h1 { font-size: 34pt; margin: 6pt 0 10pt; }
h2 { font-size: 16pt; line-height: 1.25; margin: 2pt 0 10pt; }
.eb, .sec { color: #B4501A; font-weight: 700; letter-spacing: 2pt; font-size: 9pt; margin: 0 0 4pt; }
.cover { padding-top: 40mm; }
.sub { font-size: 13pt; color: #5B6473; margin: 0 0 22mm; }
.howto { background: #F3F0EA; border-radius: 6pt; padding: 10pt 14pt; font-size: 10.5pt; line-height: 1.5; }
.howto p { margin: 0 0 6pt; }
.toc { margin-top: 12mm; font-size: 11pt; border-collapse: collapse; }
.toc td { padding: 3pt 14pt 3pt 0; } .toc td:first-child { color: #B4501A; font-weight: 700; }
.num { font-size: 9pt; color: #8A93A3; margin: 0; }
img { width: 100%; border: 1px solid #DDD6C8; border-radius: 4pt; display: block; }
.lbl { font-size: 9pt; font-weight: 700; color: #B4501A; letter-spacing: 1.5pt; text-transform: uppercase; margin: 12pt 0 4pt; }
.note { font-size: 10.5pt; line-height: 1.6; margin: 0; }
.qa { margin-top: 12pt; background: #EEF3F8; border-left: 4pt solid #3274A1; padding: 8pt 12pt; font-size: 10pt; line-height: 1.5; }
.qa p { margin: 0 0 3pt; } .qh { font-size: 8.5pt; font-weight: 700; letter-spacing: 1.5pt; color: #3274A1; text-transform: uppercase; }
.q { font-weight: 600; color: #14213D; }
.gl { border-collapse: collapse; font-size: 10pt; line-height: 1.45; width: 100%; }
.gl td { padding: 5pt 8pt 5pt 0; border-bottom: 1px solid #E5E0D6; vertical-align: top; }
.gl td:first-child { font-weight: 600; color: #14213D; width: 32%; }
"""


def slayt_goruntusu(tarayici: str, sunum_yolu: Path, n: int, hedef: Path) -> str:
    """n. slaytın ekran görüntüsünü alır, data URI döndürür."""
    subprocess.run(
        [tarayici, "--headless", "--disable-gpu", "--hide-scrollbars", "--window-size=1920,1080",
         "--virtual-time-budget=5000", f"--screenshot={hedef}", f"{sunum_yolu.as_uri()}#{n}"],
        check=True, capture_output=True,
    )
    try:  # Pillow varsa küçült ve JPEG'e çevir (PDF boyutu için)
        from PIL import Image
        im = Image.open(hedef).convert("RGB").crop((0, 0, 1920, 1050)).resize((1280, 700))
        jpg = hedef.with_suffix(".jpg")
        im.save(jpg, quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(jpg.read_bytes()).decode()
    except ImportError:
        return "data:image/png;base64," + base64.b64encode(hedef.read_bytes()).decode()


def main() -> None:
    tarayici = olustur.tarayici_bul()
    if not tarayici:
        raise SystemExit("Edge veya Chrome bulunamadı.")
    ayar = json.loads((SUNUM / "sunum.json").read_text(encoding="utf-8"))
    sira = ayar["sira"]
    notlar = json.loads((REHBER / "notlar.json").read_text(encoding="utf-8"))
    BOLUMLER = {sira.index(sid) + 1: ad for sid, ad in BOLUM_BASLARI.items()}

    olustur.CIKTI.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sunum_yolu = tmp / "sunum.html"
        sunum_yolu.write_text(olustur.sunum_html(), encoding="utf-8")

        sayfalar = [f"""<div class="page cover"><p class="eb">SUNUM REHBERİ</p><h1>VisA Anomali Tespiti</h1>
<p class="sub">{len(sira)} slayt için: slaytta ne olduğu, ne anlatılacağı ve gelebilecek sorular</p>
<div class="howto"><p><b>Nasıl kullanılır?</b></p>
<p>Her sayfada bir slayt var. <b>“Ne anlatılacak”</b> bölümü slayt gösterilirken söylenebilecek metindir; kelimesi kelimesine okumak gerekmez.</p>
<p><b>“Gelebilecek soru”</b> kutusu, o slaytta dinleyicinin sorabileceği bir soruyu ve kısa cevabını içerir.</p>
<p>Son sayfada sunumda geçen terimlerin sade açıklamaları var.</p>
<p>Toplam anlatım süresi, slayt başına yaklaşık 40–60 saniyeyle <b>25–35 dakika</b>.</p></div>
<table class="toc">{''.join(f"<tr><td>{n}</td><td>{s}</td></tr>" for n, s in BOLUMLER.items())}</table></div>"""]

        for n, sid in enumerate(sira, 1):
            print(f"[{n}/{len(sira)}] {sid}")
            gorsel = slayt_goruntusu(tarayici, sunum_yolu, n, tmp / f"s{n}.png")
            bilgi = notlar.get(sid, {"baslik": sid, "not": "(Bu slayt için not yazılmamış: sunum/rehber/notlar.json)"})
            bolum = f'<p class="sec">{BOLUMLER[n].upper()}</p>' if n in BOLUMLER else ""
            sorular = ([QA[sid]] if sid in QA else []) + EK_QA.get(sid, [])
            qa = "".join(f'<div class="qa"><p class="qh">Gelebilecek soru</p><p class="q">“{html.escape(s)}”</p>'
                         f'<p>{html.escape(c)}</p></div>' for s, c in sorular)
            sayfalar.append(f"""<div class="page">{bolum}<p class="num">Slayt {n} / {len(sira)}</p><h2>{bilgi['baslik']}</h2>
<img src="{gorsel}"><p class="lbl">Ne anlatılacak</p><p class="note">{bilgi['not']}</p>{qa}</div>""")

        sayfalar.append('<div class="page"><p class="sec">EK</p><h2>Terimler sözlüğü</h2><table class="gl">'
                        + "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>" for a, b in GLOSSARY)
                        + "</table></div>")

        fontlar = "".join(f'<link rel="stylesheet" href="{u}">' for u in ayar["fontlar"])
        rehber_html = tmp / "rehber.html"
        rehber_html.write_text(f'<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>Sunum Rehberi</title>'
                               f'{fontlar}<style>{CSS}</style></head><body>{"".join(sayfalar)}</body></html>', encoding="utf-8")
        pdf = olustur.CIKTI / "VisA_Sunum_Rehberi.pdf"
        olustur.pdf_yazdir(tarayici, rehber_html, pdf)
    print(f"PDF: {pdf}")


if __name__ == "__main__":
    main()
