# Yöntem Karşılaştırması (official bölme)

## Image AUROC

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | **0.803** | 0.968 | 0.905 | 0.892 |
| PaDiM | 0.612 | 0.902 | 0.892 | 0.802 |
| PatchCore | 0.743 | **0.994** | **0.970** | **0.902** |

## Image AP

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | **0.883** | 0.983 | 0.890 | 0.919 |
| PaDiM | 0.726 | 0.937 | 0.849 | 0.838 |
| PatchCore | 0.865 | **0.997** | **0.969** | **0.944** |

## Pixel AUROC

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | 0.980 | 0.990 | 0.993 | 0.988 |
| PaDiM | 0.926 | 0.991 | 0.990 | 0.969 |
| PatchCore | **0.984** | **0.992** | **0.997** | **0.991** |

## Pixel AP

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | 0.336 | 0.477 | 0.842 | 0.552 |
| PaDiM | 0.041 | 0.545 | 0.319 | 0.301 |
| PatchCore | **0.618** | **0.650** | **0.881** | **0.716** |

## AUPRO (FPR≤0.3)

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | **0.868** | 0.940 | 0.888 | **0.899** |
| PaDiM | 0.552 | 0.889 | 0.902 | 0.781 |
| PatchCore | 0.805 | **0.950** | **0.930** | 0.895 |

## Dice

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | **0.231** | **0.150** | 0.183 | **0.188** |
| PaDiM | 0.067 | 0.145 | **0.261** | 0.158 |
| PatchCore | 0.210 | 0.131 | 0.112 | 0.151 |

## IoU

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | **0.157** | **0.103** | 0.116 | **0.125** |
| PaDiM | 0.042 | 0.094 | **0.179** | 0.105 |
| PatchCore | 0.139 | 0.088 | 0.067 | 0.098 |

## Dice (oracle)

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | **0.254** | 0.264 | 0.219 | **0.246** |
| PaDiM | 0.067 | **0.264** | **0.252** | 0.194 |
| PatchCore | 0.253 | 0.232 | 0.178 | 0.221 |

## IoU (oracle)

| Yöntem | capsules | pipe_fryum | pcb1 | mean |
|---|---:|---:|---:|---:|
| Autoencoder | 0.185 | 0.173 | 0.170 | **0.176** |
| PaDiM | 0.042 | **0.174** | **0.179** | 0.131 |
| PatchCore | **0.198** | 0.155 | 0.149 | 0.167 |

Dice/IoU eşiği validation setindeki normal görüntülerin piksel skorlarının %99 yüzdeliğidir (test bilgisi kullanılmaz). 'oracle' sütunlarında eşik test maskelerinden (tüm test piksellerinde F1'i en yüksek yapan değer) seçilmiştir; test bilgisi kullandığı için yalnızca bilgi amaçlıdır.
