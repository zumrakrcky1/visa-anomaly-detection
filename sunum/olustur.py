"""Sunumu slayt kaynaklarından üretir.

Kullanım (depo kökünden):
    python sunum/olustur.py          # sunum/cikti/VisA_Anomali_Sunumu.html
    python sunum/olustur.py --pdf    # + aynı klasöre PDF (Edge veya Chrome gerekir)

Slaytları değiştirmek için sunum/slaytlar/*.html dosyalarını, sırayı değiştirmek
veya slayt eklemek için sunum/sunum.json'daki "sira" listesini düzenleyin.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"

TARAYICI_ADAYLARI = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser", "msedge",
]


def tarayici_bul() -> str | None:
    for aday in TARAYICI_ADAYLARI:
        if Path(aday).exists():
            return aday
        yol = shutil.which(aday)
        if yol:
            return yol
    return None


def gorsel_gom(html: str) -> str:
    """src="gorseller/..." gibi göreli yolları base64 olarak HTML'e gömer."""
    def degistir(m: re.Match) -> str:
        yol = (KOK / m.group(1)).resolve()
        if not yol.exists():
            raise FileNotFoundError(f"Görsel bulunamadı: {yol}")
        mime = "image/png" if yol.suffix.lower() == ".png" else "image/jpeg"
        return f'src="data:{mime};base64,{base64.b64encode(yol.read_bytes()).decode()}"'
    return re.sub(r'src="(?!data:|https?:)([^"]+)"', degistir, html)


def sunum_html() -> str:
    ayar = json.loads((KOK / "sunum.json").read_text(encoding="utf-8"))
    stil = (KOK / "stil.css").read_text(encoding="utf-8")
    slaytlar = []
    for n, sid in enumerate(ayar["sira"], 1):
        h = (KOK / "slaytlar" / f"{sid}.html").read_text(encoding="utf-8")
        h = h.replace('<p class="pnum"></p>', f'<p class="pnum">{n}</p>')
        slaytlar.append(gorsel_gom(h))
    fontlar = "\n".join(f'<link rel="stylesheet" href="{u}">' for u in ayar["fontlar"])
    return f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8">
<title>{ayar["baslik"]}</title>
{fontlar}
<style>
{stil}
html, body {{ margin: 0; background: #0B1222; }}
section {{ width: 1920px; height: 1080px; position: relative; overflow: hidden; }}
.pnum::after {{ content: none; }}
#stage {{ position: fixed; inset: 0; }}
#stage section {{ position: absolute; left: 50%; top: 50%; transform-origin: center; display: none; }}
#stage section.on {{ display: flex; }}
#hint {{ position: fixed; right: 12px; bottom: 8px; font: 13px Arial; color: #8FA3BF; }}
@media print {{
  @page {{ size: 1920px 1080px; margin: 0; }}
  html, body {{ background: none; }}
  #stage {{ position: static; }}
  #stage section {{ position: relative; left: 0; top: 0; transform: none !important; display: flex !important; page-break-after: always; }}
  #hint {{ display: none; }}
  .in {{ animation: none !important; }}
}}
</style></head><body>
<div id="stage">
{chr(10).join(slaytlar)}
</div>
<div id="hint">← → gezin · F tam ekran</div>
<script>
const S = [...document.querySelectorAll('#stage section')];
let i = Math.max(0, Math.min(S.length - 1, (parseInt(location.hash.slice(1)) || 1) - 1));
function fit() {{
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  S.forEach(s => s.style.transform = `translate(-50%, -50%) scale(${{k}})`);
}}
function show() {{
  S.forEach((s, j) => s.classList.toggle('on', j === i));
  history.replaceState(null, '', '#' + (i + 1));
}}
addEventListener('keydown', e => {{
  if (['ArrowRight', 'PageDown', ' '].includes(e.key)) i = Math.min(S.length - 1, i + 1);
  else if (['ArrowLeft', 'PageUp'].includes(e.key)) i = Math.max(0, i - 1);
  else if (e.key === 'Home') i = 0;
  else if (e.key === 'End') i = S.length - 1;
  else if (e.key.toLowerCase() === 'f') {{ document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); return; }}
  else return;
  show();
}});
addEventListener('click', e => {{ if (!e.target.closest('a')) {{ i = Math.min(S.length - 1, i + 1); show(); }} }});
addEventListener('resize', fit);
fit(); show();
</script></body></html>"""


def pdf_yazdir(tarayici: str, html_yolu: Path, pdf_yolu: Path) -> None:
    subprocess.run(
        [tarayici, "--headless", "--disable-gpu", "--no-pdf-header-footer",
         "--virtual-time-budget=8000", f"--print-to-pdf={pdf_yolu}", html_yolu.as_uri()],
        check=True, capture_output=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pdf", action="store_true", help="HTML'e ek olarak PDF de üret")
    args = p.parse_args()

    CIKTI.mkdir(exist_ok=True)
    html_yolu = CIKTI / "VisA_Anomali_Sunumu.html"
    html_yolu.write_text(sunum_html(), encoding="utf-8")
    print(f"HTML: {html_yolu}")

    if args.pdf:
        tarayici = tarayici_bul()
        if not tarayici:
            raise SystemExit("PDF için Edge veya Chrome bulunamadı. HTML'i tarayıcıda açıp Ctrl+P ile PDF'e yazdırabilirsiniz.")
        pdf_yolu = CIKTI / "VisA_Anomali_Sunumu.pdf"
        pdf_yazdir(tarayici, html_yolu, pdf_yolu)
        print(f"PDF:  {pdf_yolu}")


if __name__ == "__main__":
    main()
