# Sunum

Projenin Türkçe sunumu (32 slayt) ve sunum rehberi. Slaytlar düz HTML + CSS olarak yazıldı. Bir metin düzenleyiciyle değiştirilip tek komutla yeniden üretilebilir.

## Hazır dosyalar

| Dosya | İçerik |
|---|---|
| [`cikti/VisA_Anomali_Sunumu.pdf`](cikti/VisA_Anomali_Sunumu.pdf) | Sunum, her sayfa bir slayt |
| [`cikti/VisA_Sunum_Rehberi.pdf`](cikti/VisA_Sunum_Rehberi.pdf) | Her slayt için görüntü, ne anlatılacağı ve gelebilecek bir soru; sonda terimler sözlüğü |

Sunumu tam ekran göstermek için HTML sürümünü üretin (aşağıda). Tarayıcıda açılır, ← → ile gezilir, **F** tam ekran yapar. Görseller dosyanın içine gömülüdür, internet olmadan da çalışır. Yalnızca yazı tipleri Google Fonts'tan yüklenir; internet yoksa benzer bir yazı tipi kullanılır.

## Üretmek

Depo kökünden:

```bash
python sunum/olustur.py --pdf          # cikti/VisA_Anomali_Sunumu.html ve .pdf
python sunum/rehber/rehber_olustur.py  # cikti/VisA_Sunum_Rehberi.pdf
```

Çizgi grafikli iki slayt (`ae-kayip`, `sonuc-roc`) veriden üretilir; veri değişirse önce bunları yenileyin:

```
python -m make_roc_curves     # results/comparison/official/roc_curves.json (kayıtlı modellerle, eğitimsiz)
python sunum/grafikler.py     # slaytlar/ae-kayip.html ve sonuc-roc.html
```

PDF ve rehber için Microsoft Edge veya Google Chrome gerekir (betik kendisi bulur). Yalnızca `python sunum/olustur.py` HTML'i üretir; o HTML tarayıcıda Ctrl+P ile de PDF'e yazdırılabilir.

## Değiştirmek

| Ne değişecek? | Hangi dosya? |
|---|---|
| Bir slaytın metni, sayısı, kodu | `slaytlar/<slayt-adı>.html` |
| Slayt sırası; slayt ekleme/çıkarma | `sunum.json` içindeki `"sira"` listesi |
| Renkler, yazı boyutları, ortak görünüm | `stil.css` |
| Görseller | `gorseller/` (nitel karşılaştırma şekilleri `../docs/figures/` altından gelir) |
| Rehberdeki anlatım metni | `rehber/notlar.json` |
| Rehberdeki sorular ve sözlük | `rehber/sorular.py` |

**Önce doldurulması gerekenler:** `slaytlar/cover.html` ve `slaytlar/kapanis.html` içindeki `[Ekip üyelerinin adları]` ve `[Ders adı]`.

### Slayt dosyalarının yapısı

Her slayt 1920×1080 boyutunda bir `<section>`'dır:

```html
<section id="ornek">
<div class="head">
<p class="eyebrow">KÜÇÜK ÜST BAŞLIK</p>
<h2>Slaytın ana başlığı</h2>
</div>
<p class="lead">Gövde metni…</p>
<div class="foot"><p>VisA Anomali Tespiti</p><p class="pnum"></p></div>
</section>
```

- Sayfa numarası (`pnum`) otomatik dolar.
- Kullanılabilir hazır sınıflar `stil.css` içindedir: `split`/`col` (sütunlar), `cards`/`card` (kartlar), `code` + `ln good`/`ln bad`/`cm` (kod blokları), `chart`/`bar` ve `hrow`/`hbar` (çubuk grafikler), `tbl` (tablo), `dark`/`accent` (koyu ve turuncu arka planlı slayt).
- Yeni slayt eklemek için mevcut bir slaytı kopyalayın, `id`'sini ve dosya adını değiştirin, adını `sunum.json`'daki `"sira"` listesine ekleyin.
- Değişiklikten sonra `python sunum/olustur.py` ile yeniden üretip tarayıcıda kontrol edin. Yazı slayta sığmazsa alt kısımdan taşar.

Renkler (rapordaki grafiklerle aynı): Autoencoder `#3274A1`, PaDiM `#E1812C`, PatchCore `#3A923A`, lacivert `#14213D`, vurgu `#B4501A`.

Görseller: VisA veri seti (Amazon), CC BY 4.0.
