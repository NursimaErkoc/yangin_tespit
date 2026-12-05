# Proje Durumu

*Son güncelleme: 2026-12-05*

**Proje:** D-Fire üzerinde 4 sınıflı (yok / yangın / duman / ikisi) görüntü sınıflandırma. AI For Mankind bağımsız duman testi için kullanılacak.
**Kararlar:** FLAME ve Corsican projeden çıkarıldı. Görev sınıflandırma; YOLO isteğe bağlı ve en sonda.

## Aşamalar

| # | Aşama | Durum |
|---|---|---|
| 1 | Repo iskeleti | ✅ Bitti |
| 2 | Veri hazırlama (D-Fire etiket, dedup, bölme) | ✅ Bitti |
| 2b | Veri analizi (EDA, grafikler) — Faz 1 şartı | ✅ Bitti (`results/eda/`) |
| 2c | Faz 1 raporu ve sunumu | ✅ Hazır (`rapor/`) |
| 3 | Klasik ML baseline (HSV+LBP, SVM/RF) | ✅ Bitti |
| 4 | Derin öğrenme eğitimi (CNN, ResNet50, MobileNetV3) | ✅ Bitti (3 model × 3 seed, Colab) |
| 5 | Değerlendirme (eşik, Grad-CAM, AI For Mankind testi) | ✅ Bitti (`results/`) |
| 6 | Faz 2 raporu ve sunumu | 🟡 Taslak hazır (`rapor/Faz2_*`), öğrenci kontrolü bekliyor |

## Sonuçlar

**Veri (yinelenenler elendikten sonra, 16.619 görüntü)**

| Bölme | yok | yangın | duman | ikisi |
|---|---|---|---|---|
| train | 4.420 | 594 | 2.947 | 2.914 |
| val | 780 | 105 | 520 | 515 |
| test | 1.699 | 200 | 1.059 | 866 |

21.527 görüntüden 4.908'i (%23) birebir aynı hash nedeniyle elendi.

**Klasik ML (test seti)**

| Model | Doğruluk | Makro-F1 | Yangın duyarlılığı |
|---|---|---|---|
| SVM (RBF) | 0.752 | 0.707 | 0.78 |
| Random Forest | 0.809 | 0.779 | 0.63 |

**Derin modeller (test, doğrulama eşiği, 3 seed ort.)**

| Model | Doğruluk | Makro-F1 | AFM duman duyarlılığı |
|---|---|---|---|
| Temel CNN | 0.798 | 0.690 | 0.723 |
| MobileNetV3-L | 0.932 | 0.892 | 0.774 |
| ResNet50 | 0.933 | 0.893 | 0.782 |

FLAME ablation yapılmadı (yangın var/yok duyarlılığı ≈ 0,95). Yalnız yangın sınıfı duyarlılığı 0,72–0,75.

## Faz 1 çıktıları
- Rapor: `rapor/Faz1_Raporu.docx` ve `.pdf`; sunum: `rapor/Faz1_Sunum.pptx`
- Veri analizi: `src/eda.py` → `results/eda/` (grafikler, `summary.json`)
- AI For Mankind v1.0 (744 görüntü) indirildi; yalnızca duman, negatif örnek yok
- Önemli bulgular: sınıf dengesizliği 7,67×; yangın kutularının %63'ü görüntünün %1'inden küçük; D-Fire'dan %23 yinelenen elendi; iki kaynak arasında parlaklık farkı

## Dengesizlik kararı (2026-11-09)
Eğitim çok etiketli yapıldı (yangın var/yok + duman var/yok, 4 sınıf türetilir). Dış veri (FLAME yangın görüntüleri) yalnızca ilk eğitimde yangın duyarlılığı zayıf çıkarsa, sadece eğitime eklenip ablation olarak raporlanacak. Kod 60 görüntülük alt kümeyle hata vermediği doğrulandı; gerçek eğitim henüz yapılmadı.

## Neredeyse aynı kareler kararı (2026-12-04)
Colab'da veri hazırlama Faz 1 bölmesini birebir üretti (10.875 / 1.920 / 3.824). Test'e phash Hamming uzaklığı ≤ 2 olan 1.412, ≤ 4 olan 2.367 train/val görüntüsü var (12.795'in %11 / %18,5'i). **Karar:** bölme değiştirilmedi (Faz 1 ile kıyas korunur); `src.evaluate` tüm test ile "temiz" test (Hamming > 4 ve > 8) metriklerini ayrı raporlar → `results/clean_test.md`. Fark, sızıntının etkisi olarak raporlanacak.

## Sıradaki adımlar
1. Faz 2 raporu/sunumunu oku (`python rapor/make_faz2.py` ile yeniden üretilir; python-docx, python-pptx gerekir).
2. Hocanın şablonu/teslim tarihi gelirse uyarla.
3. Not defteri, README ve yeni dosyaları GitHub'a gönder.

## Bilinen sınırlılıklar ve notlar
- "Yangın" sınıfı küçük (test 200, val 105); metrikleri oynak olabilir, makro-F1 ve sınıf başı duyarlılık esas alınacak.
- Sadece birebir aynı hash elendi; çok benzer kareler kalmış olabilir (klasik ML'in %81'e ulaşması bunun bir işareti olabilir). Raporda sınırlılık olarak yazılacak.
- D-Fire ağırlıklı yer kamerası görüntüsü; rapordaki "drone" vurgusu yumuşatılmalı.
- AI For Mankind yalnızca duman içerir; bağımsız testte sadece duman var/yok metriği hesaplanacak.
- Yangın sınıfı zayıf çıkarsa FLAME yangın görüntüleri yalnızca eğitime eklenip ablation olarak karşılaştırılabilir.
- Rapor (`yangin_tespiti_on_rapor.*`) hâlâ eski 4 veri setli hâliyle duruyor; güncellenecek.

## Nasıl çalıştırılır
```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.prepare_data --dfire_dir data/D-Fire
.venv\Scripts\python -m src.classical_baseline
.venv\Scripts\python -m src.cache_images
.venv\Scripts\python -m src.train --model mobilenetv3 --seed 0
```
