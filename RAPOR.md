# VisA Veri Setinde Endüstriyel Anomali Tespiti: Autoencoder, PaDiM ve PatchCore Karşılaştırması

## Özet

Bu çalışmada endüstriyel görsel denetim için üç denetimsiz anomali tespiti yaklaşımı aynı koşullarda karşılaştırılmıştır. Yaklaşımlardan biri yeniden yapılandırma temelli bir **Autoencoder** ailesidir (V1–V5). Diğer ikisi, önceden eğitilmiş CNN özelliklerine dayanan **PaDiM** ve **PatchCore**'dur. Deneyler VisA veri setinin üç kategorisinde (`capsules`, `pipe_fryum`, `pcb1`) ve resmî 1-sınıf bölmesinde yapılmıştır.

Yöntemler görüntü düzeyinde tespit (Image AUROC/AP), piksel düzeyinde konumlandırma (Pixel AUROC/AP, AUPRO) ve segmentasyon (Dice/IoU) açısından değerlendirilmiştir. Tüm eşikler ve ayarlar test setine bakılmadan seçilmiştir.

- **Görüntü düzeyinde tespit:** PatchCore en iyi sonucu verdi (ortalama Image AUROC 0.902).
- **Konumlandırma:** Özellik uzayında çalışan Autoencoder (V4) PatchCore'la neredeyse eşit çıktı (AUPRO 0.899'a karşı 0.895) ve en yüksek Dice'ı verdi (0.188).
- **PaDiM'in zayıf noktası:** Nesnelerin rastgele dağıldığı `capsules` kategorisinde belirgin biçimde geride kaldı (Image AUROC 0.612). Konum başına dağılım varsayımı bu kategoride geçerli değil.

## 1. Problem ve Veri Seti

Endüstriyel üretimde kusurlu örnekler nadirdir ve çeşitlidir. Bu yüzden yöntemler yalnızca **normal** görüntülerle eğitilir ve test sırasında normalden sapmayı anomali olarak işaretler. Bir yöntemden iki çıktı beklenir:

1. **Görüntü skoru:** görüntünün kusurlu olup olmadığını gösterir.
2. **Anomali haritası:** kusurun görüntüde nerede olduğunu gösterir.

**VisA** (Visual Anomaly, Zou vd., 2022) 12 kategoride 10.821 görüntü ve piksel düzeyinde kusur maskeleri içerir. Üç kategori, birbirinden farklı zorlukları temsil ettikleri için seçilmiştir:

| Kategori | Özellik | Zorluk |
|---|---|---|
| `capsules` | Çok sayıda nesne, rastgele konum ve yönelim | Konuma bağlı modellerin varsayımı bozulur; kusurlar çok küçük |
| `pipe_fryum` | Tek nesne, sabit konum | Doku ve renk farklılıkları |
| `pcb1` | Tek kart, karmaşık yapı | İnce bileşen kusurları, yansıyan yüzeyler |

### 1.1 Veri bölmesi

VisA'nın resmî 1-sınıf bölmesi (`split_csv/1cls.csv`) kullanılmıştır. Bu sayede sonuçlar literatürle karşılaştırılabilir. Resmî eğitim kümesindeki normal görüntülerin %15'i sabit bir tohumla (seed = 42) validation'a ayrılmıştır. Validation yalnızca normal görüntü içerir ve iki amaçla kullanılır: Autoencoder eğitiminde erken durdurma ve segmentasyon eşiğinin seçimi.

| Kategori | Eğitim | Validation | Test (normal) | Test (anomali) |
|---|---:|---:|---:|---:|
| capsules | 461 | 81 | 60 | 100 |
| pipe_fryum | 382 | 68 | 50 | 100 |
| pcb1 | 768 | 136 | 100 | 100 |

Tüm görüntüler 256×256 piksele yeniden boyutlandırılmıştır.

## 2. Yöntemler

### 2.1 Autoencoder ailesi (V1–V5)

Autoencoder yalnızca normal görüntülerle, girdisini yeniden üretmek üzere eğitilir. Kusurlu bölgeleri iyi yeniden üretemeyeceği varsayılır; bu yüzden **yeniden yapılandırma hatası** anomali haritası olarak kullanılır. Görüntü skoru, haritadaki en yüksek %1'lik piksellerin ortalamasıdır.

| Sürüm | Mimari | Eğitim | Anomali haritası |
|---|---|---|---|
| V1 | 4 katmanlı Conv / ConvTranspose AE | MSE, 100 epoch | Ham L1 farkı, görüntü skoru maksimum |
| V2 | V1 modeli | — | Gaussian ile yumuşatılmış L1, top-%1 skor |
| V3 | Residual bloklar + bilinear upsample (checkerboard etkisi yok) | 0.5·L1 + 0.1·MSE + 0.4·(1−SSIM), cosine LR | Yumuşatılmış L1 |
| V4 | Donuk ResNet18 (layer1–3, 448 kanal) özelliklerini yeniden üreten AE (DFR) | MSE + 0.5·kosinüs, 60 epoch | Özellik uzayında L2 + kosinüs farkı |
| V5 | V3 mimarisi, denoising | Girdiye Gaussian gürültü + rastgele blok maskeleme | Yumuşatılmış L1 |

Ana karşılaştırmada Autoencoder'ı **V4_FeatureAE** temsil eder. Bu seçim, resmî bölmedeki sonuçlar görülmeden, önceki deneylerde (eski bölmede) en iyi çıkan varyant olarak `config.AE_MAIN_VARIANT` ile sabitlenmiştir. Seçim tamamen bağımsız değildir: eski bölmenin test sonuçlarına dayanır ve kusurlu test görüntüleri iki bölmede büyük ölçüde ortaktır. Ancak V4 ile ondan sonraki en iyi varyant arasındaki fark büyüktür (ortalama Image AUROC 0.892'ye karşı V5'in 0.806'sı); seçim resmî bölmede yapılsaydı da değişmezdi.

V4'ün donuk bir ImageNet ResNet18 kullandığını belirtmek gerekir. Dolayısıyla üç yöntemin üçü de önceden eğitilmiş özelliklerden yararlanır. Görüntüyü piksel düzeyinde, tamamen sıfırdan eğitilen en güçlü varyant **V3**'tür (Bölüm 4).

### 2.2 PaDiM (Defard vd., 2020)

Ağ hiç eğitilmez; ImageNet ile eğitilmiş ResNet18 donuk kullanılır.

1. `layer1–3` özellikleri 64×64 çözünürlükte birleştirilir (448 kanal). Bellek ve kararlılık için bunlardan rastgele 100 kanal seçilir (makaledeki R18-Rd100 ayarı).
2. Her piksel konumu *(i, j)* için normal eğitim görüntülerinden çok değişkenli bir Gauss dağılımı N(μᵢⱼ, Σᵢⱼ) kestirilir. Kovaryansa ε = 0.01 düzenlileştirme eklenir.
3. Testte her konumun **Mahalanobis uzaklığı** anomali haritasıdır. Harita σ = 4 ile yumuşatılır; görüntü skoru haritanın maksimumudur.

Ortalama ve kovaryans, tüm gömmeleri bellekte tutmadan, batch batch ve float64 hassasiyetle biriktirilmiştir.

### 2.3 PatchCore (Roth vd., 2022)

Bu yöntemde de ağ donuktur; WideResNet50 kullanılır.

1. `layer2` ve `layer3` özelliklerinde her konumun 3×3 komşuluğu ortalanır (yerel bağlam). `layer3`, `layer2` çözünürlüğüne (32×32) büyütülür ve iki katman birleştirilip 1024 boyuta indirilir.
2. Tüm normal eğitim patch'leri bir **memory bank** oluşturur; örneğin pcb1 için 786.432 patch.
3. Memory bank, **greedy k-center coreset** ile %10'a indirilir. Bu yöntem, özellik uzayını en iyi kapsayan alt kümeyi seçer. Mesafeler 128 boyutlu rastgele bir izdüşümde hesaplanır (Johnson–Lindenstrauss).
4. Testte her patch'in memory bank'teki **en yakın komşusuna uzaklığı** anomali haritasıdır (σ = 4 ile yumuşatılır). Görüntü skoru en yüksek patch skorudur.

4 GB GPU belleğine sığmak için tam memory bank CPU'da float16 olarak tutulmuştur.

## 3. Değerlendirme Protokolü

| Metrik | Ne ölçer |
|---|---|
| Image AUROC / AP | Görüntü düzeyinde normal/anomali ayrımı (eşikten bağımsız) |
| Pixel AUROC | Piksel düzeyinde ayrım. Anomali pikselleri çok az olduğu için kolayca ~0.99'a doyar |
| Pixel AP | Piksel düzeyinde precision-recall. Sınıf dengesizliğinde AUROC'tan çok daha ayırt edicidir |
| AUPRO | Per-Region Overlap eğrisinin FPR ≤ 0.3'e kadar normalize alanı. Her kusur bölgesini eşit ağırlıkla sayar, küçük kusurları ihmal etmez (MVTec/VisA standardı) |
| Dice / IoU | Eşiklenmiş haritanın gerçek maskeyle örtüşmesi (anomali görüntülerinde ortalama) |

**Test bilgisinin sızdırılmaması.** Segmentasyon eşiği test maskelerine bakılmadan seçilmiştir. Eşik, validation setindeki *normal* görüntülerin piksel skorlarının %99 yüzdeliğidir. Bu, normal piksellerde yaklaşık %1 yanlış pozitif kabul etmek demektir.

Karşılaştırma için, eşiği test maskelerinden seçen eski yöntemin sonuçları da `Dice (oracle)` adıyla verilmiştir. Bu değerler test bilgisi kullandığı için adil değildir. Ayrıca havuzlanmış piksel F1'ini maksimize ettiğinden, görüntü başına ortalama Dice için her zaman bir üst sınır da değildir.

AUPRO uygulaması, her eşiği tek tek deneyen doğrudan bir hesapla doğrulanmıştır. Rastgele haritada beklenen 0.15 değerini verir.

## 4. Sonuçlar

### 4.1 Ana karşılaştırma

| Metrik | Yöntem | capsules | pipe_fryum | pcb1 | **Ortalama** |
|---|---|---:|---:|---:|---:|
| **Image AUROC** | Autoencoder (V4) | **0.803** | 0.968 | 0.905 | 0.892 |
| | PaDiM | 0.612 | 0.902 | 0.892 | 0.802 |
| | PatchCore | 0.743 | **0.994** | **0.970** | **0.902** |
| **Pixel AUROC** | Autoencoder (V4) | 0.980 | 0.990 | 0.993 | 0.988 |
| | PaDiM | 0.926 | 0.991 | 0.990 | 0.969 |
| | PatchCore | **0.984** | **0.992** | **0.997** | **0.991** |
| **Pixel AP** | Autoencoder (V4) | 0.336 | 0.477 | 0.842 | 0.552 |
| | PaDiM | 0.041 | 0.545 | 0.319 | 0.301 |
| | PatchCore | **0.618** | **0.650** | **0.881** | **0.716** |
| **AUPRO** | Autoencoder (V4) | **0.868** | 0.940 | 0.888 | **0.899** |
| | PaDiM | 0.552 | 0.889 | 0.902 | 0.781 |
| | PatchCore | 0.805 | **0.950** | **0.930** | 0.895 |
| **Dice** | Autoencoder (V4) | **0.231** | **0.150** | 0.183 | **0.188** |
| | PaDiM | 0.067 | 0.145 | **0.261** | 0.158 |
| | PatchCore | 0.210 | 0.131 | 0.112 | 0.151 |

Image AP, IoU ve oracle metrikleri dahil tüm tablolar `python -m compare_methods` ile `results/comparison/official/comparison.md` dosyasına yazılır.

![Image AUROC](docs/figures/comparison_image_auroc.png)
![AUPRO](docs/figures/comparison_aupro.png)
![Pixel AP](docs/figures/comparison_pixel_ap.png)
![Dice](docs/figures/comparison_dice.png)

### 4.2 Nitel karşılaştırma

Aşağıdaki şekillerde her kategoriden eşit aralıklarla seçilmiş üç anomali görüntüsü gösterilmektedir. Örnekler, yöntemlerin iyi göründüğü görüntülerden seçilmemiştir.

Haritalar her yöntemin kendi validation değerlerine göre ölçeklenmiştir: 0, normal piksellerin medyanıdır; 1, Dice/IoU eşiğidir. Beyaz kontur eşiği geçen bölgeyi, yeşil kontur gerçek kusuru gösterir.

![capsules](docs/figures/qualitative_capsules.png)
![pipe_fryum](docs/figures/qualitative_pipe_fryum.png)
![pcb1](docs/figures/qualitative_pcb1.png)

### 4.3 Autoencoder varyantları

Tüm varyantlar aynı bölme ve aynı eşik protokolüyle değerlendirilmiştir.

| Varyant | Image AUROC (ort.) | Pixel AUROC | Pixel AP | AUPRO | Dice |
|---|---:|---:|---:|---:|---:|
| V1 ConvAE (ham) | 0.611 | 0.769 | 0.046 | 0.600 | 0.062 |
| V2 ConvAE (yumuşatılmış) | 0.671 | 0.872 | 0.091 | 0.706 | 0.076 |
| V3 ResAE (yumuşatılmış) | 0.796 | 0.861 | 0.161 | 0.859 | 0.168 |
| V3 ResAE (perceptual fark) | 0.597 | 0.817 | 0.083 | 0.627 | 0.075 |
| **V4 FeatureAE** | **0.892** | **0.988** | **0.552** | **0.899** | **0.188** |
| V5 DenoisingAE | 0.806 | 0.839 | 0.171 | 0.850 | 0.186 |
| *V4 FeatureAE (test-ayarlı, oracle)* | *0.897* | *0.986* | *0.536* | *0.899* | *0.186* |

![Autoencoder varyantları](docs/figures/ae_variants_image_auroc.png)

### 4.4 Ablasyon: örnekleme katmanı ve kayıp fonksiyonu

Piksel uzayındaki Autoencoder'da iki tasarım kararının etkisi ayrıca ölçülmüştür. Tüm modeller aynı protokolle eğitilmiştir: 40 epoch, AdamW (lr 1e-3), cosine LR, en iyi validation kaybı, tek tohum (42). Değerlendirmede yumuşatılmış L1 haritası ve val-normal eşiği kullanılmıştır. Toplam 24 model eğitilmiştir. Combined + MaxPool/Bilinear modeli iki deneyde ortaktır.

**Örnekleme.** Kayıp fonksiyonu Combined (0.5·L1 + 0.1·MSE + 0.4·(1−SSIM)) olarak sabitlenmiştir.

| Varyant | capsules | pipe_fryum | pcb1 | Image AUROC (ort.) | Pixel AP | AUPRO | Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stride + Bilinear | 0.846 | 0.868 | 0.776 | 0.830 | 0.152 | 0.846 | 0.162 |
| **MaxPool + Bilinear** | **0.878** | **0.893** | 0.770 | **0.847** | **0.192** | **0.862** | **0.176** |
| AvgPool + Bilinear | 0.867 | 0.878 | 0.753 | 0.833 | 0.165 | 0.855 | 0.166 |
| Stride + ConvTranspose | 0.763 | 0.885 | 0.415 | 0.688 | 0.103 | 0.757 | 0.087 |

**Kayıp fonksiyonu.** Mimari MaxPool + Bilinear olarak sabitlenmiştir.

| Kayıp | capsules | pipe_fryum | pcb1 | Image AUROC (ort.) | Pixel AP | AUPRO | Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| MSE | 0.871 | 0.893 | 0.819 | 0.861 | 0.185 | 0.850 | 0.168 |
| L1 | 0.850 | 0.876 | 0.709 | 0.811 | 0.139 | 0.835 | 0.141 |
| L1 + MSE | 0.854 | 0.887 | 0.777 | 0.840 | 0.152 | 0.840 | 0.145 |
| **L1 + SSIM** | **0.880** | 0.883 | **0.844** | **0.869** | 0.189 | 0.860 | **0.176** |
| Combined | 0.878 | **0.893** | 0.770 | 0.847 | **0.192** | **0.862** | **0.176** |

(Kategori sütunları Image AUROC'tur.)

![Ablasyon](docs/figures/ablation_image_auroc.png)

**Bulgular.**

- **ConvTranspose açık ara en kötü seçimdir.** Ortalama Image AUROC 0.688'dir ve pcb1'de 0.415'e, yani rastgele tahminin altına düşer. Muhtemel neden şudur: ConvTranspose'un ürettiği damalı (checkerboard) desen, normal görüntülerde de yüksek yeniden yapılandırma hatası üretir. Bu hata, kartın ince ve tekrarlayan yapısıyla birleşince normal ile kusurlu ayrılamaz. Bilinear upsample ile bu sorun ortadan kalkar. V3'te bilinear tercih edilmesinin gerekçesi budur.
- **Bilinear yukarı örneklemede alt örnekleme türü ikincil önemdedir.** Üç varyant 0.830–0.847 aralığındadır. MaxPool bütün piksel ve bölge metriklerinde hafifçe öndedir.
- **Yalnız L1'e SSIM eklemek belirgin iyileştirir.** Yalnız L1 en zayıf kayıptır (0.811). Yapısal benzerliği ölçen SSIM eklendiğinde ortalama 0.869'a, pcb1'de 0.709'dan 0.844'e çıkılır. Bu, SSIM içeren her kaybın en iyi olduğu anlamına gelmez: yalnız MSE (0.861), SSIM içeren Combined'dan (0.847) daha iyidir. L1 + SSIM ile Combined arasındaki fark küçüktür: L1 + SSIM tespitte, Combined Pixel AP ve AUPRO'da öndedir.
- **Farklar küçüktür ve tek tohumla ölçülmüştür.** 0.01–0.02 düzeyindeki farkların gürültü olabileceği unutulmamalıdır. Yalnızca ConvTranspose'un ve yalnız L1'in geride kalması güçlü bir bulgudur.
- **Aynı piksel AE, daha kısa eğitimle daha iyi.** Ablasyon modelleri V3 ile aynı büyüklüktedir (latent 48 kanal, yaklaşık 1.03 M parametre); Stride + Bilinear varyantı V3'ün mimarisinin birebir aynısıdır. Fark eğitimdedir: V3 80 epoch ve girdiye σ = 0.03 gürültüyle, ablasyon modelleri 40 epoch ve gürültüsüz eğitilmiştir. Buna rağmen ablasyon modelleri ortalamada V3'ün (0.796) üzerindedir (Stride + Bilinear 0.830, MaxPool + Bilinear 0.847). Bir hipotez, uzun eğitilen Autoencoder'ın fazla genelleşip kusurlu bölgeleri de iyi yeniden üretmesi ve böylece kusurda hatanın yükselmemesidir. Bu ayrıca test edilmemiştir ve tek tohumla ölçülmüştür. MaxPool + Bilinear modeli capsules'ta 0.878'e ulaşır; bu, V3'ün (0.842) ve V4 FeatureAE'nin (0.803) üzerindedir. Ancak pcb1'de 0.77–0.84'te kalır ve V4'ün (0.905) gerisindedir. Kapsüllerde piksel düzeyindeki renk ve şekil bilgisi yeterlidir. Parlak ve ince yapılı kartta ise önceden eğitilmiş özellikler belirleyicidir.


## 5. Tartışma

**PaDiM'in capsules'taki başarısızlığı.** PaDiM her piksel konumu için ayrı bir dağılım öğrenir. Bu, nesnelerin her görüntüde aynı yerde durduğunu varsayar. `capsules`'ta kapsüller rastgele dağıldığından bir konumdaki "normal" dağılım çok geniş kalır ve küçük kusurlar ayırt edilemez. Sonuç olarak PaDiM'in Image AUROC'u 0.612, Pixel AP'si 0.041'dir. Nitel şekilde de PaDiM gerçek kusuru kaçırıp görüntü kenarlarında yanlış alarm üretmektedir.

PatchCore'un memory bank'i ve V4'ün evrişimli yapısı konumdan bağımsızdır; bu yüzden bu kategoride çok daha iyidir. Nesnenin sabit durduğu `pcb1`'de ise PaDiM rekabetçidir ve en yüksek Dice'ı verir (0.261).

**Tespit ile konumlandırma farklı şeyler.** PatchCore görüntü düzeyinde en iyi yöntemdir, fakat Dice'ta en geridedir. Anomali haritası 32×32 çözünürlükte hesaplandığı için (PaDiM ve V4'te 64×64) kusur bölgeleri büyütülüp taşkın çıkar. Bu durum `pcb1` nitel şeklinde açıkça görülür. Yüksek AUROC, iyi bir segmentasyon anlamına gelmez.

**Dice'ın genel olarak düşük olmasının nedeni.** Dice tüm yöntemlerde 0.13–0.26 aralığındadır. Nitel şekillerde görüldüğü gibi, küçük kusurlarda üç yöntem de kusuru doğru yerde bulmaktadır. Ancak eşiği geçen bölge gerçek maskeden birkaç kat büyüktür. Bunun üç nedeni vardır:

- Anomali haritaları 4–8 kat düşük çözünürlüklü özellik haritalarından büyütülmektedir.
- Haritalar σ = 4 ile yumuşatılmaktadır.
- Birkaç piksellik bir kusurda, sınırdaki küçük bir taşma bile Dice'ı sert biçimde düşürür.

Yani düşük Dice, kusurun bulunamadığı anlamına gelmez; bulunan bölgenin kaba olduğunu gösterir. Yüksek AUPRO değerleri (0.78–0.90) de bunu doğrulamaktadır.

**Pixel AUROC yanıltıcı olabilir.** Kusurlu pikseller toplamın çok küçük bir kısmı olduğu için Pixel AUROC üç yöntemde de 0.97–0.99 aralığına doyar. Pixel AP aynı yöntemleri 0.30 ile 0.72 arasında ayırır. Bu yüzden konumlandırma için AUPRO ve Pixel AP daha bilgilendiricidir.

**Özellik uzayı, piksel uzayından üstün.** Piksel tabanlı Autoencoder'lar (V1–V3, V5) `pcb1` gibi yansıyan ve ince yapılı yüzeylerde zayıftır. Örneğin V3'ün pcb1'deki Image AUROC'u 0.678'dir. Bu modeller normal yüzeyleri de mükemmel yeniden üretemez ve yeniden yapılandırma hatası kusur dışı bölgelerde de yükselir.

Aynı yeniden yapılandırma fikrini ImageNet özellik uzayında uygulayan V4, pcb1'de 0.905'e çıkar. Ortalama sonuçta da PatchCore'la neredeyse aynı düzeye gelir. Piksel uzayı ailesinde ise iki iyileştirme belirgin fark yaratmıştır: yumuşatma (V1 → V2) ve residual mimari ile SSIM kaybı (V2 → V3).

**Test üzerinde ayar yapmanın etkisi küçük.** Test sonuçlarına bakılarak ayarlanmış V4 harita parametreleri ortalama Image AUROC'u yalnızca +0.005 artırmıştır. Önceden sabitlenmiş ana varyantın sonuçları bu yüzden güvenilirdir.

**Literatürle tutarlılık.** VisA makalesi (Zou vd., 2022) kategori bazında sonucu yalnızca PaDiM için verir; karşılaştırma bu yüzden PaDiM üzerinden yapılmıştır. Makalenin ResNet-50 ile bildirdiği Image AUROC değerleri capsules 0.66, pcb1 0.92, pipe_fryum 0.97'dir; bizim ResNet18 ile elde ettiğimiz değerler 0.61, 0.89 ve 0.90'dır. Değerlerimiz biraz düşük ama aynı mertebededir ve iki çalışmada da capsules açık ara en zor kategoridir. Bu, uygulamanın doğruluğuna dair bir işarettir. PatchCore için kategori bazında karşılaştırılabilir bir kaynak değerimiz yoktur.

## 6. Sınırlılıklar

- **Tek tohum.** Tüm sonuçlar tek bir tohumla (seed = 42) üretilmiştir. Kategori başına test kümesi küçük olduğundan (150–200 görüntü), 0.01–0.02'lik farklar anlamlı olmayabilir.
- **Çözünürlük.** 256×256 çözünürlük, özellikle `capsules`'taki çok küçük kusurlar için düşüktür. Makalelerde genellikle daha yüksek çözünürlük veya merkez kırpma kullanılır.
- **Eşik seçimi.** Dice/IoU, %99'luk normal yüzdelik eşiğine bağlıdır. Farklı bir yanlış pozitif toleransı sıralamayı değiştirebilir.
- **PatchCore basitleştirmeleri.** Makaledeki görüntü skoru yeniden ağırlıklandırması kullanılmamış, skor en yüksek patch uzaklığıdır. Coreset mesafeleri de rastgele izdüşümde, yaklaşık olarak hesaplanmıştır.
- **Önceden eğitilmiş özellikler.** PaDiM ve PatchCore'da ağ eğitimi yoktur. Bu yöntemlerin gücü ImageNet ile eğitilmiş özelliklerden gelir.

## 7. Tekrarlanabilirlik

```powershell
.\.venv\Scripts\python.exe -m methods.autoencoder.train --version all
.\.venv\Scripts\python.exe -m methods.autoencoder.test
.\.venv\Scripts\python.exe -m methods.autoencoder.experiments   # pooling ve kayıp ablasyonları
.\.venv\Scripts\python.exe -m methods.padim.train
.\.venv\Scripts\python.exe -m methods.padim.test
.\.venv\Scripts\python.exe -m methods.patchcore.train
.\.venv\Scripts\python.exe -m methods.patchcore.test
.\.venv\Scripts\python.exe -m compare_methods
.\.venv\Scripts\python.exe -m make_qualitative_figure
```

Donanım: NVIDIA RTX 2050 (4 GB). PyTorch 2.5.1 + CUDA 12.1.

Yaklaşık süreler:
- PaDiM: kategori başına 15 saniyenin altında.
- PatchCore: kategori başına 1.5–6 dakika (coreset seçimi dahil).
- Autoencoder V1–V5: toplam yaklaşık 2 saat.

## Kaynaklar

- Zou, Y., Jeong, J., Pemula, L., Zhang, D., Dabeer, O. (2022). *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation.* ECCV. (VisA veri seti)
- Defard, T., Setkov, A., Loesch, A., Audigier, R. (2020). *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization.* ICPR Workshops.
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., Gehler, P. (2022). *Towards Total Recall in Industrial Anomaly Detection.* CVPR.
- Shi, Y., Yang, J., Qi, Z. (2021). *Unsupervised Anomaly Segmentation via Deep Feature Reconstruction.* Neurocomputing. (V4 / DFR)
- Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., Steger, C. (2021). *The MVTec Anomaly Detection Dataset.* IJCV. (AUPRO metriği)
- Bergmann, P., Löwe, S., Fauser, M., Sattlegger, D., Steger, C. (2019). *Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders.* VISAPP. (SSIM kaybı)
