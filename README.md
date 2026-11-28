# VisA Endüstriyel Anomali Tespiti Projesi

Bu proje, **VisA** veri seti üzerinde üç farklı anomali tespiti yöntemini (**ConvAutoencoder**, **PaDiM**, **PatchCore**) ortak veri, bölme ve değerlendirme standartlarıyla karşılaştırmak için hazırlanmıştır.

## Proje Klasör Yapısı

```text
derin_ö_proje/
├── Untitled9.ipynb            # İlk baseline deney notebook'u (referans)
├── requirements.txt           # Ortak Python paketleri (CUDA cu121 dahil)
├── README.md
├── config/
│   └── config.py              # Ortak yollar, kategoriler, seed, split oranları
├── common/
│   ├── dataset.py             # VisA dosya keşfi, train/val/test bölme, Dataset sınıfları
│   ├── data_loader.py         # Transform ve DataLoader oluşturma
│   ├── metrics.py             # Image AUROC, Pixel AUROC, Dice, IoU, CSV kayıt
│   ├── visualization.py       # Loss eğrisi, anomaly map overlay, yöntem karşılaştırması
│   └── utils.py               # Seed sabitleme, GPU/CPU cihaz seçimi, klasör yardımcıları
├── methods/
│   ├── autoencoder/           # 1. Yöntem: ConvAutoencoder (model, anomaly_map, train, test)
│   ├── padim/                 # 2. Yöntem: PaDiM çalışma alanı
│   └── patchcore/             # 3. Yöntem: PatchCore çalışma alanı
├── data/                      # İsteğe bağlı data/VisA/ konumu (kök VisA/ da otomatik algılanır)
├── checkpoints/               # Eğitilen model ağırlıkları (yöntem bazlı)
└── results/                   # Grafikler, örnek çıktılar ve metrik CSV dosyaları
```

## Kurulum (Yeni Bilgisayarda)

1. Proje klasöründe sanal ortam oluşturun:
   ```powershell
   python -m venv .venv
   ```
2. Sanal ortamı aktive edin ve paketleri kurun:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. GPU doğrulaması yapın:
   ```powershell
   .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   ```
4. VisA veri setini proje kökündeki `VisA/` veya `data/VisA/` klasörüne çıkarın.

## Çalıştırma (Jupyter Notebook veya Terminal)

Her ekip üyesi kendi klasörü altındaki `.ipynb` dosyasını VS Code'da hücre hücre çalıştırabilir (kernel: `anomaly-venv`):
- **Autoencoder:** `methods/autoencoder/autoencoder.ipynb`
- **PaDiM:** `methods/padim/padim.ipynb`
- **PatchCore:** `methods/patchcore/patchcore.ipynb`

İsterseniz aynı işlemleri terminalden `.py` betikleri olarak da çalıştırabilirsiniz:

### Autoencoder
```powershell
.\.venv\Scripts\python.exe -m methods.autoencoder.train
.\.venv\Scripts\python.exe -m methods.autoencoder.test
```

### PaDiM / PatchCore (Ekip Çalışma Alanları)
Her ekip üyesi kendi klasörü altında (`methods/padim/` veya `methods/patchcore/`) geliştirme yaparken `config.config` ve `common.*` modüllerini ortak kullanır:
```powershell
.\.venv\Scripts\python.exe -m methods.padim.train
.\.venv\Scripts\python.exe -m methods.patchcore.train
```

## Ortak Değerlendirme Kuralları
- Tüm yöntemler aynı `SEED = 42` ve aynı `Train (0.70) / Val (0.15) / Test (0.15 normal + tüm anomaly)` ayrımını kullanır.
- Test değerlendirmeleri `common.metrics.evaluate_anomaly_detection` üzerinden **Image AUROC**, **Pixel AUROC**, **Dice** ve **IoU** metrikleriyle raporlanır.
