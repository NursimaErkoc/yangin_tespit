# Proje Durumu

*Son güncelleme: 2026-12-08*

> **Yeni oturum için:** Önce bu dosyayı oku. Sıradaki iş **"Yapılacaklar"** listesindeki işaretlenmemiş ilk maddedir; maddeler sırayla yapılacak. Bir madde bitince işaretle ve altına kısa sonuç yaz. Kullanıcıyla Türkçe konuşulur.

**Proje:** D-Fire üzerinde 4 sınıflı (yok / yangın / duman / ikisi) görüntü sınıflandırma; bağımsız duman testi AI For Mankind (AFM). Ders: Uygulamalı Yapay Zeka. Hocanın rapor şablonu yok; **SON TESLİM: 22.12.2026 23.59 (LMS).** Kılavuz (`faz2.zip`): rapor IEEE bildiri şablonunda PDF, Faz 1 analizleri dahil; sunum PDF olarak yüklenecek; kod herkese açık GitHub deposunda, rapor tesliminden önce son commit.
**Kararlar:** FLAME ve Corsican projeden çıkarıldı. Görev sınıflandırma; YOLO isteğe bağlı ve en sonda.
**Repo:** https://github.com/NursimaErkoc/yangin_tespit (`main`). Eğitim Colab T4'te yapılıyor (`notebooks/colab_egitim.ipynb`).

## Aşamalar

| # | Aşama | Durum |
|---|---|---|
| 1–3 | Repo, veri hazırlama, EDA, Faz 1 raporu/sunumu, klasik ML | ✅ |
| 4 | Derin öğrenme (CNN, ResNet50, MobileNetV3; 3 seed) | ✅ |
| 5 | Değerlendirme (eşik, Grad-CAM, temiz test, AFM testi) | ✅ (`results/`) |
| 6 | Faz 2 raporu ve sunumu | 🟡 Taslak (`rapor/Faz2_*`); aşağıdaki eksikler giderilecek |

## Teslim dosyaları (2026-12-08'de kılavuza göre yeniden üretildi)
- Rapor: `rapor/Faz2_Raporu.docx/.pdf` (11 sayfa). Üretici `rapor/make_bildiri.py` (şablon `rapor/rapor_sablonu.docx`).
- Sunum: `rapor/Faz2_Sunum.pptx/.pdf` (24 slayt). Üretici `rapor/make_sunum.py`. Ortak sayılar `rapor/ortak.py`; diyagramlar `rapor/make_diyagram.py`.
- `make_faz2.py` kaldırıldı (aşağıdaki eski maddelerde geçen adı budur).
- [ ] **Kullanıcıdan:** üniversite, şehir, e-posta → yerel `rapor/kisisel.json` (git dışı).
- **Depoda kişisel bilgi olmayacak** (öğrenci no, ad, hoca adı). `rapor/` bilgisiz sürümdür. LMS'ye `teslim/` (git dışı) yüklenir: `make_bildiri.py --teslim` ve `make_sunum.py --teslim`, ardından Word/PowerPoint'ten PDF. Faz 1 asılları `teslim/faz1/`.
- Eski commit'lerde bilgiler hâlâ duruyor; geçmişi yeniden yazmak için kullanıcı onayı gerekiyor.
- [ ] Kılavuzdaki "tebligat" (sürüm kontrolü, özel optimizasyon kategorisi) görülmedi; kullanıcıya sor.
- [ ] Sunumda kod açtırılabilir: yerelde çalışır demo hazırla.

## Yapılacaklar (2026-12-05 detaylı analizinden)

### 1. Rapor/sunum düzeltmeleri — yeniden eğitim yok
Kaynak: `rapor/make_faz2.py` (tablolar `results/`'tan okunur, metindeki sayılar elle yazılı).
- [x] "Test bölmesi korunmuş" ifadesi yanıltıcı: yinelenen eleme testten de 482 görüntü çıkardı (4306 → 3824); orijinal D-Fire testiyle birebir kıyaslanamaz.
- [x] "Birebir aynı" → "aynı algısal özet (phash)"; dosyaların birebir aynı olduğu doğrulanmadı.
- [x] Benzer kare sızıntısının boyutunu yaz: testin 1447/3824'ünün (%38) Hamming ≤ 4 train/val komşusu var (≤ 8: 1834). Güçlü modeller temiz testte ~2–3 makro-F1 puanı kaybediyor. Sahne bazlı bölme yok. Faz 1'deki "sızıntısız" ifadesi abartılı.
- [x] MobileNetV3 ≈ ResNet50 yalnızca D-Fire'da net. AFM duyarlılığı, eşik 0,5: MNv3 .617±.041, ResNet .762±.077; doğrulama eşiği: .774 / .782 (MNv3 eşikleri .39/.15/.10 çok düşük; tohum bazında ver). Özet, slayt ve model önerisindeki "0,96 → 0,78" ifadesini buna göre düzelt.
- [x] Grad-CAM yorumunu yumuşat: olasılığı ≈ 0 olan sınıfın haritası normalize edilince yine kırmızı bölge gösterir.
- [x] Doğrulama kümesi eğitimden rastgele ayrıldı, benzer kare içerebilir → sınırlılık.
- [x] 320–384 px deneyi Faz 1'de yazılmıştı, yapılmadı → açıkça belirt.
- [x] FLAME kararının gerekçesini yaz (yangın var/yok ≈ .95, ama yalnız yangın sınıfı .72–.75).
- [x] Literatür karşılaştırması (kısa tartışma + tablo; Faz 1 planında vardı).
- [x] OOD / dağılım kayması kaynakları ekle: Hendrycks & Gimpel, ICLR 2017 (arXiv 1610.02136); Muksimova & Umirzakova, Sensors 2026, 26(19):6020 (PMC13667166; sonuç tablosu doğrulanmadı). Kaynak [10]–[12] de doğrulanacak.
- [x] "Erken tespit" ve "drone/uç cihaz" iddialarını yumuşat (alarm süresi ölçülmedi, süre yalnızca T4'te). Yanlış alarm oranının sahadaki anlamını tartış (MNv3 dumansız-alevsiz görüntülerde ≈ %3,6).
- [ ] Veri kaynağını doğru yaz: Colab'da D-Fire.zip mi Kaggle kopyası (`sayedgamal99/smoke-fire-detection-yolo`) mı kullanıldı? **Kullanıcıya sor.**

**Sonuç (2026-12-05):** Veri kaynağı maddesi dışındakiler `make_faz2.py`'a işlendi; docx/pptx/pdf yeniden üretildi (10 sayfa, 11 slayt). Hendrycks & Gimpel [13] eklendi. Muksimova & Umirzakova **eklenmedi** (PMC bot kontrolü, doğrulanamadı). [10]–[11] arama sonuçlarıyla doğrulandı; [12]'nin yalnızca sayfa numaraları (618–626) teyit edilemedi.

### 2. OOD AUC ve yanlış alarm — yeniden eğitim yok
Hocanın Faz 1'de işaret ettiği "OOD AUD/AUC" büyük ihtimalle bağımsız testte AUC (kesin değil).
- [x] AFM yalnızca pozitif içeriyor → dumansız negatif bul. Aday: HPWREN FIgLib tutuşma öncesi kareleri (**erişim ve kullanım koşulları henüz kontrol edilmedi**).
- [x] `src/eval_afm.py` görüntü başına olasılıkları kaydetsin; AUC, precision, yanlış alarm oranı hesaplasın.
- [x] Rapor ve sunuma ekle.

**Sonuç (2026-12-05):** 150 FIgLib dizisinden 750 tutuşma öncesi kare (`python -m src.fetch_figlib_neg`), ağırlıklar yerel `checkpoints/` içinde; `python -m src.eval_afm --neg_dir data/figlib_neg/images --out results/afm_neg_eval.json`. **`--out` vermezsen Colab'dan gelen `results/afm_eval.json` ezilir.** `afm_neg_eval.json` içindeki `daytime` anahtarı ayrıca elle hesaplandı. Duman AUC: CNN .50, MNv3 .78, ResNet50 .86 (yalnız gündüz .46/.77/.86). Yanlış alarm (0,5 / val): CNN .55/.68, MNv3 .21/.39, ResNet .14/.18. Rapor (Tablo 9) ve sunuma eklendi.

### 3. Hata analizi — yeniden eğitim yok
**Başlamadan:** D-Fire görüntüleri yerelde yok (`data/D-Fire/` gerekli, ~3 GB). AFM kutu boyutu analizi D-Fire olmadan başlayabilir (`results/afm_probs.csv` + AFM XML). Kullanıcıya hâlâ sorulacak: Colab'da veri kaynağı D-Fire.zip miydi, Kaggle kopyası mı?

- [ ] AFM kaçırmalarını duman kutusu boyutuna göre ayır (AFM XML etiketleri); mümkünse kamera/sekans bazında.
- [ ] D-Fire test duyarlılığını yangın/duman kutusu boyutuna göre ayır.
- [ ] D-Fire train ile AFM arasında phash benzerlik taraması (bağımsızlık kontrolü).
- [ ] İsteğe bağlı: küçük bir örneklemde etiket gürültüsü kontrolü.

### 4. İstatistik — yeniden eğitim yok
- [ ] Bootstrap güven aralıkları (yalnız yangın sınıfı n=200); std şu an ddof=0.

### 5. Ek deneyler — yeniden eğitim gerekir (zaman kalırsa)
**Uyarı:** `train.py` çalıştırırken ayrı `--out` ve `--ckpt_dir` ver; yoksa mevcut sonuç ve ağırlıkların üzerine yazar. ~100 sn/epoch ≈ 35 dk/koşu.
- [ ] MobileNetV3 384 px.
- [ ] Ön eğitimsiz ResNet50 veya MobileNetV3 (`--no_pretrained`) ablation.
- [ ] İsteğe bağlı: Temel CNN'i daha uzun eğit (en iyi epoch 18–19/20); güçlü augmentation; YOLO.

### 6. Teslim ve repo
- [ ] Teslim tarihi ve yapay zekâ kullanım beyanı gerekip gerekmediği.
- [ ] `requirements.txt` sürümlerini sabitle.
- [ ] `makaleler/` içindeki yayıncı PDF'leri GitHub'da (repo herkese açıksa telif sorunu; görünürlük kontrol edilmedi). Eski `yangin_tespiti_on_rapor.*` depodan çıkarıldı (yerelde duruyor). PDF'leri silmeden önce kullanıcıya sor.
- [ ] Değişiklikleri GitHub'a gönder (kullanıcı isteyince).

## Sonuçlar

**Veri (21.527'den 4.908'i, %23, aynı phash nedeniyle elendi; 16.619 görüntü)**

| Bölme | yok | yangın | duman | ikisi |
|---|---|---|---|---|
| train | 4.420 | 594 | 2.947 | 2.914 |
| val | 780 | 105 | 520 | 515 |
| test | 1.699 | 200 | 1.059 | 866 |

**Test (n=3824; derin modeller: doğrulama eşiği, 3 seed ort.)**

| Model | Doğruluk | Makro-F1 | Yalnız yangın duyarlılığı | Duman AUC | AFM duman duyarlılığı (eşik 0,5 / val) |
|---|---|---|---|---|---|
| SVM (RBF) | .752 | .707 | .78 | – | – |
| Random Forest | .809 | .779 | .63 | – | – |
| Temel CNN | .798 | .690 (0,5 eşikte .716) | .23 | .919 | .577 / .723 |
| MobileNetV3-L | .932 | .892 | .72 | .987 | .617 / .774 |
| ResNet50 | .933 | .893 | .75 | .988 | .762 / .782 |

Not: "yalnız yangın sınıfı duyarlılığı" ile "yangın var/yok duyarlılığı" (derin modellerde ≈ .95) farklı ölçülerdir, karıştırma.

**Neredeyse aynı kareler kararı (2026-12-04):** bölme değiştirilmedi (Faz 1 ile kıyas için); `src.evaluate` tüm test ve temiz test (Hamming > 4, > 8) metriklerini ayrı raporlar → `results/clean_test.md`.

## Dosyalar ve çalıştırma
- Rapor/sunum betikleri python-docx ve python-pptx ister (proje `.venv` içinde yok). PDF'ler Word/PowerPoint'ten dışa aktarılır.
- AFM: `data/AFM_v1/afm_v1.zip` aslında tar.gz; macOS `._*` dosyaları silinmeli (Colab hücresi bunu yapıyor).
- Yerel kurulum:
```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.prepare_data --dfire_dir data/D-Fire
.venv\Scripts\python -m src.classical_baseline
.venv\Scripts\python -m src.cache_images
.venv\Scripts\python -m src.train --model mobilenetv3 --seed 0
```
- Model ağırlıkları yalnızca Google Drive'da (`MyDrive/yangin_tespit/checkpoints`).
