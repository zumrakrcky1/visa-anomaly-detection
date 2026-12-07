# VisA Endüstriyel Anomali Tespiti

**VisA** veri setinin üç kategorisinde (`capsules`, `pipe_fryum`, `pcb1`) üç anomali tespiti yöntemini aynı veri bölmesi ve aynı metriklerle karşılaştırır:

| Yöntem | Fikir | Eğitim |
|---|---|---|
| **Autoencoder** (V1–V5) | Normal görüntüyü (veya CNN özelliklerini) yeniden üretmeyi öğrenir; yeniden üretim hatası anomali skorudur | Gradyanla eğitilir |
| **PaDiM** (Defard vd., 2020) | Her piksel konumu için ResNet18 özelliklerinin Gauss dağılımı; Mahalanobis uzaklığı skordur | Ağ donuk, yalnızca μ/Σ kestirilir |
| **PatchCore** (Roth vd., 2022) | WideResNet50 patch özelliklerinden coreset memory bank; en yakın komşu uzaklığı skordur | Ağ donuk, yalnızca memory bank oluşturulur |

## Klasör Yapısı

```text
visa-anomaly-detection/
├── config/config.py            # Yollar, kategoriler, seed, bölme modu, eşik ve coreset ayarları
├── common/
│   ├── dataset.py              # Resmî/özel bölme (get_category_split), Dataset sınıfları
│   ├── data_loader.py          # Transform ve DataLoader oluşturma
│   ├── metrics.py              # Image/Pixel AUROC, AP, AUPRO, Dice, IoU, eşik seçimi
│   ├── visualization.py        # Loss eğrisi, anomaly map overlay, karşılaştırma grafikleri
│   └── utils.py                # Seed, cihaz seçimi, bölmeye göre checkpoint/result klasörleri
├── methods/
│   ├── autoencoder/            # V1 ConvAE, V3 ResAE, V4 FeatureAE, V5 DenoisingAE + ablasyonlar
│   ├── padim/                  # model, anomaly_map, train, test, padim.ipynb
│   └── patchcore/              # model, anomaly_map, train, test, patchcore.ipynb
├── compare_methods.py          # Üç yöntemin sonuçlarını tek tablo/grafikte birleştirir
├── make_qualitative_figure.py  # Aynı görüntülerde üç yöntemin anomali haritaları
├── RAPOR.md                    # Proje raporu (yöntemler, sonuçlar, tartışma)
├── docs/figures/               # Raporda kullanılan şekiller
├── sunum/                      # Sunum (düzenlenebilir HTML slaytlar), PDF'ler ve sunum rehberi
├── tests/                      # Metrik ve veri bölmesi testleri (python -m pytest tests)
├── notebooks/                  # İlk Colab baseline notebook'u (arşiv)
├── data/VisA/                  # Veri seti (git'e eklenmez)
├── checkpoints/<yöntem>/<bölme>/
└── results/<yöntem>/<bölme>/   # metrics.csv, örnek görseller; results/comparison/<bölme>/
```

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

VisA veri setini (`VisA_20220922.tar`) `data/VisA/` altına çıkarın. `data/VisA/split_csv/1cls.csv` dosyası resmî bölme için gereklidir.

## Çalıştırma

Tüm komutlar proje kökünden çalıştırılır:

```powershell
# 1) Autoencoder (V1, V3, V4, V5) eğitimi ve tüm varyantların değerlendirmesi
.\.venv\Scripts\python.exe -m methods.autoencoder.train --version all
.\.venv\Scripts\python.exe -m methods.autoencoder.test

# 2) PaDiM
.\.venv\Scripts\python.exe -m methods.padim.train
.\.venv\Scripts\python.exe -m methods.padim.test

# 3) PatchCore
.\.venv\Scripts\python.exe -m methods.patchcore.train
.\.venv\Scripts\python.exe -m methods.patchcore.test

# 4) Karşılaştırma tablosu ve grafikleri -> results/comparison/<bölme>/
.\.venv\Scripts\python.exe -m compare_methods

# 5) (İsteğe bağlı) Autoencoder pooling/upsampling ve kayıp fonksiyonu ablasyonları (~2,5 saat, RTX 2050)
.\.venv\Scripts\python.exe -m methods.autoencoder.experiments

# 6) Üç yöntemin aynı görüntülerdeki haritaları (nitel karşılaştırma)
.\.venv\Scripts\python.exe -m make_qualitative_figure
```

Aynı adımlar `methods/<yöntem>/<yöntem>.ipynb` notebook'larından hücre hücre de çalıştırılabilir. Autoencoder notebook'u keşif/ablasyon kaydıdır; raporlanan Autoencoder sonuçları `methods.autoencoder.test` ile üretilir.

4 GB GPU'da Autoencoder eğitimi batch 16 ile yapılır (`AE_BATCH_SIZE`). Batch 32 belleği taşırıp Windows sürücüsünün sistem RAM'ine geçmesine ve eğitimin ~10 kat yavaşlamasına yol açıyordu.

## Testler

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

AUPRO, her eşiği tek tek deneyen yavaş bir tanımla karşılaştırılır. Dice/IoU ve eşik seçimi de test edilir. Veri seti varsa, bölmelerin kesişmediği ve her anomalinin maskesi olduğu da doğrulanır.

## Ortak Değerlendirme Kuralları

**Veri bölmesi** (`config.SPLIT_MODE`):
- `"official"` (varsayılan): VisA'nın resmî 1-sınıf bölmesi (`split_csv/1cls.csv`). Test seti resmî testtir; sonuçlar literatürle karşılaştırılabilir. Resmî train normallerinin %15'i sabit seed ile validation'a ayrılır.
- `"custom"`: Eski bölme. Normaller %70/%15/%15, tüm anomaliler teste girer.

Checkpoint ve sonuçlar bölmeye göre ayrı klasörlere yazılır. Böylece bir bölmeyle eğitilmiş model, diğer bölmenin testinde (eğitim görüntülerini içerebilecek) yanlışlıkla kullanılamaz.

| Kategori | Train | Validation | Test normal | Test anomali |
|---|---:|---:|---:|---:|
| capsules | 461 | 81 | 60 | 100 |
| pipe_fryum | 382 | 68 | 50 | 100 |
| pcb1 | 768 | 136 | 100 | 100 |

**Metrikler** (`common.metrics.evaluate_anomaly_detection`):
- **Image AUROC / Image AP:** görüntü düzeyinde normal/anomali ayrımı.
- **Pixel AUROC / Pixel AP:** piksel düzeyinde konumlandırma. Anomali pikselleri çok az olduğu için AP daha ayırt edicidir.
- **AUPRO:** Per-Region Overlap eğrisinin FPR ≤ 0.3 aralığındaki normalize alanı. Her anomali bölgesini eşit ağırlıkla sayar (MVTec AD/VisA standardı).
- **Dice / IoU:** Eşik, test maskelerine bakılmadan **validation setindeki normal görüntülerin piksel skorlarının %99 yüzdeliğinden** seçilir (`PIXEL_THRESHOLD_QUANTILE`).
- **Dice / IoU (oracle):** Eşik test maskelerinden seçilir (tüm test piksellerinde F1'i en yüksek yapan eşik; eski yöntem). Test bilgisi kullandığı için adil değildir, yalnızca bilgi amaçlı raporlanır. Görüntü başına ortalama Dice'ı maksimize etmediği için her zaman üst sınır değildir.

**Test bilgisi sızdırmama:** Hiçbir hiperparametre ve eşik test setine bakılarak seçilmez. Ana tabloda Autoencoder'ı temsil eden varyant `config.AE_MAIN_VARIANT` (V4_FeatureAE) ile önceden sabitlenmiştir. Test sonuçlarına göre ayarlanmış V4 harita parametreleri yalnızca `V4_FeatureAE_tuned_oracle` satırı olarak ablasyon tablosunda gösterilir.

## Sonuçlar

Resmî bölmede ortalama (3 kategori):

| Yöntem | Image AUROC | Pixel AUROC | Pixel AP | AUPRO | Dice |
|---|---:|---:|---:|---:|---:|
| Autoencoder (V4_FeatureAE) | 0.892 | 0.988 | 0.552 | **0.899** | **0.188** |
| PaDiM | 0.802 | 0.969 | 0.301 | 0.781 | 0.158 |
| PatchCore | **0.902** | **0.991** | **0.716** | 0.895 | 0.151 |

Kategori bazlı sonuçlar, şekiller, Autoencoder ablasyonları ve tartışma için: **[RAPOR.md](RAPOR.md)**. Sunum ve sunum rehberi: **[sunum/](sunum/README.md)**. Güncel tablolar `python -m compare_methods` ile `results/comparison/official/comparison.md` dosyasına yazılır.
