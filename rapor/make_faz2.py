"""Faz 2 raporu (makale formatı) ve sunumu üretir. Sayılar results/ içindeki dosyalardan okunur.

Gerekli: python-docx, python-pptx.  Depo kökünden:  python rapor/make_faz2.py
"""
import copy
import csv
import json
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation
from pptx.util import Emu, Pt as PPt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, OUT = ROOT / "results", ROOT / "results" / "figures", ROOT / "rapor"
MODELS = ["cnn", "mobilenetv3", "resnet50"]
NAMES = {"cnn": "Temel CNN", "mobilenetv3": "MobileNetV3-L", "resnet50": "ResNet50"}


def load(p):
    return json.loads((RES / p).read_text(encoding="utf-8"))


def tr(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def pm(values):
    return f"{tr(np.mean(values))} ± {tr(np.std(values))}"


runs = {m: [load(f"{m}_seed{s}.json") for s in range(3)] for m in MODELS}
classical = load("classical_full.json")
afm = load("afm_eval.json")
clean = list(csv.DictReader((RES / "clean_test_per_seed.csv").open(encoding="utf-8")))


def col(m, get, key="test_tuned_thr"):
    return [get(r[key]) for r in runs[m]]


# ---------------- tablolar (rapor ve sunum ortak) ----------------
T_MAIN = [["Model", "Doğruluk", "Makro-F1", "Parametre (M)", "ms/görüntü"]]
for r in classical["results"]:
    T_MAIN.append([r["model"], tr(r["test_acc"]), tr(r["test_macro_f1"]), "—", "—"])
for m in MODELS:
    T_MAIN.append([NAMES[m], pm(col(m, lambda t: t["acc"])), pm(col(m, lambda t: t["macro_f1"])),
                   tr(runs[m][0]["params"] / 1e6, 1), tr(np.mean([r["ms_per_image"] for r in runs[m]]), 1)])

T_CLASS = [["Model", "yok", "yalnız yangın", "yalnız duman", "ikisi"]]
for r in classical["results"]:
    T_CLASS.append([r["model"]] + [tr(r["test_per_class_recall"][c]) for c in ("yok", "yangin", "duman", "ikisi")])
for m in MODELS:
    T_CLASS.append([NAMES[m]] + [pm(col(m, lambda t: t["recall"][c])) for c in ("yok", "yangin", "duman", "ikisi")])

T_BIN = [["Model", "Hedef", "Kesinlik", "Duyarlılık", "F1", "ROC-AUC"]]
for m in MODELS:
    for k, n in (("fire", "yangın"), ("smoke", "duman")):
        T_BIN.append([NAMES[m], n] + [pm(col(m, lambda t: t[k][q])) for q in ("precision", "recall", "f1", "auc")])

T_THR = [["Model", "Makro-F1 (eşik 0,5)", "Makro-F1 (doğrulama eşiği)"]]
for m in MODELS:
    T_THR.append([NAMES[m], pm(col(m, lambda t: t["macro_f1"], "test")), pm(col(m, lambda t: t["macro_f1"]))])

T_CLEAN = [["Model", "Test alt kümesi", "n", "Doğruluk", "Makro-F1"]]
for m in MODELS:
    for sub in ("tüm test", "temiz (Hamming > 4)", "temiz (Hamming > 8)"):
        g = [r for r in clean if r["model"] == NAMES[m] and r["alt küme"] == sub]
        T_CLEAN.append([NAMES[m], sub, g[0]["n"], pm([float(r["acc"]) for r in g]),
                        pm([float(r["macro_f1"]) for r in g])])

T_AFM = [["Model", "D-Fire duman duyarlılığı", "AFM, eşik 0,5", "AFM, doğrulama eşiği", "AFM yangın alarmı"]]
for m in MODELS:
    a, b = afm["summary"][f"{m}|0.5"], afm["summary"][f"{m}|val"]
    T_AFM.append([NAMES[m], tr(np.mean(col(m, lambda t: t["smoke"]["recall"]))),
                  f"{tr(a['smoke_recall'][0])} ± {tr(a['smoke_recall'][1])}",
                  f"{tr(b['smoke_recall'][0])} ± {tr(b['smoke_recall'][1])}", tr(b["fire_false_alarm"][0])])


T_AFM_SEED = [["Model", "Tohum", "Duman eşiği", "AFM, eşik 0,5", "AFM, doğrulama eşiği"]]
for m in MODELS:
    for sd in range(3):
        a, b = [next(r for r in afm["runs"] if r["model"] == m and r["seed"] == sd and r["threshold"] == t)
                for t in ("0.5", "val")]
        T_AFM_SEED.append([NAMES[m], str(sd), tr(b["thr"][1], 2), tr(a["smoke_recall"]), tr(b["smoke_recall"])])

FA_MNV3 = 100 * (1 - np.mean(col("mobilenetv3", lambda t: t["recall"]["yok"])))

T_LIT = [["Çalışma", "Veri", "Görev", "Bildirilen sonuç", "Bağımsız test"],
         ["Shamsoshoara vd. [1]", "FLAME", "İkili sınıflandırma", "Test doğruluğu %76,23", "Farklı drone"],
         ["Joshi vd. [2]", "FLAME (RGB)", "İkili sınıflandırma", "En iyi tekli model %77; oylama %91", "Farklı drone"],
         ["Mamadaliev vd. [3]", "D-Fire (rastgele bölme)", "Nesne tespiti", "mAP@0,5 %79,4", "Yok"],
         ["Kumar vd. [5]", "Corsican, FLAME, duman verisi", "Segmentasyon", "Duman IoU 0,759 (MobileNetV3)", "Yalnızca nitel"],
         ["Bu çalışma", "D-Fire", "Dört sınıf", "Makro-F1 ≈ 0,89", "AFM (yalnız duman)"]]


neg = load("afm_neg_eval.json")
T_NEG = [["Model", "ROC-AUC", "AUC (yalnız gündüz)", "Yanlış alarm, 0,5", "Kesinlik, 0,5",
          "Yanlış alarm, doğr. eşiği", "Kesinlik, doğr. eşiği"]]
for m in MODELS:
    a, b = neg["summary"][f"{m}|0.5"], neg["summary"][f"{m}|val"]
    T_NEG.append([NAMES[m], tr(a["smoke_auc"][0]), tr(neg["daytime"]["smoke_auc"][m])]
                 + [tr(x[k][0]) for x in (a, b) for k in ("smoke_false_alarm", "smoke_precision")])


# ---------------- rapor ----------------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.5)
for name, size in (("Normal", 11), ("Heading 1", 13), ("Heading 2", 11.5), ("Title", 16)):
    st = doc.styles[name]
    st.font.name, st.font.size = "Calibri", Pt(size)
    rpr = st.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    for a in list(fonts.attrib):
        if "Theme" in a:
            del fonts.attrib[a]
    fonts.set(qn("w:eastAsia"), "Calibri")
    if name != "Normal":
        st.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)
doc.styles["Normal"].paragraph_format.space_after = Pt(6)
counter = {"t": 0, "f": 0}


def p(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, italic=False, size=None, style=None):
    par = doc.add_paragraph(style=style)
    run = par.add_run(text)
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    par.alignment = align
    return par


def h(text, level=1):
    doc.add_heading(text, level)


def bullets(items):
    for i in items:
        p(i, style="List Bullet")


def table(rows, caption):
    counter["t"] += 1
    c = p(f"Tablo {counter['t']}. {caption}", WD_ALIGN_PARAGRAPH.LEFT, True, 10)
    c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style, t.alignment = "Light Grid Accent 1", WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.text = v
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = 0
            par.paragraph_format.keep_with_next = i < len(rows) - 1
            par.runs[0].font.size = Pt(8.5)
    doc.add_paragraph()


def figure(path, caption, width=16):
    counter["f"] += 1
    doc.add_picture(str(path), width=Cm(width))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    last.paragraph_format.keep_with_next = True
    p(f"Şekil {counter['f']}. {caption}", WD_ALIGN_PARAGRAPH.LEFT, True, 10)


title = doc.add_heading("Derin Öğrenme Tabanlı Orman Yangını ve Duman Tespiti: "
                        "Mimarilerin Karşılaştırılması ve Bağımsız Veriyle Genelleme Testi", 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
for line in ("Nursima Erkoç (241230028)", "Uygulamalı Yapay Zekâ Dersi — Faz 2 Raporu",
             "Ders Sorumlusu: Dr. Öğr. Üyesi Hayri İncekara", "Kod: github.com/NursimaErkoc/yangin_tespit"):
    p(line, WD_ALIGN_PARAGRAPH.CENTER, size=10).paragraph_format.space_after = 0

h("Özet")
p("Bu çalışmada açık alan görüntüleri dört sınıfa (yok, yangın, duman, ikisi) ayrılmış; elle tasarlanmış "
  "özelliklere dayanan iki klasik model (SVM, Random Forest), sıfırdan eğitilen bir evrişimli ağ ve ImageNet ön "
  "eğitimli iki ağ (MobileNetV3-Large, ResNet50) D-Fire veri setinde karşılaştırılmıştır. Derin modeller yangın "
  "var/yok ve duman var/yok olmak üzere çok etiketli olarak, üçer rastgele tohumla eğitilmiştir. "
  f"3.824 görüntülük testte MobileNetV3-Large {tr(np.mean(col('mobilenetv3', lambda t: t['macro_f1'])))}, "
  f"ResNet50 {tr(np.mean(col('resnet50', lambda t: t['macro_f1'])))} makro-F1 elde etmiştir; MobileNetV3-Large "
  "D-Fire testinde yaklaşık 5,6 kat daha az parametreyle benzer başarı vermiştir. Eğitimde hiç kullanılmayan AI For Mankind "
  "verisinde (744 dumanlı görüntü) duman duyarlılığı güçlü modellerde yaklaşık 0,96 düzeyinden, 0,5 eşiğinde "
  "0,62 (MobileNetV3-Large) ve 0,76'ya (ResNet50), doğrulama eşiğinde 0,77 ve 0,78'e düşmüştür. Bu sonuç, aynı "
  "kaynaktan ayrılan test kümesinin sahadaki başarıyı olduğundan yüksek "
  "gösterebileceğine işaret etmektedir. Aynı kamera ağından alınan 750 dumansız kare eklendiğinde duman "
  "ROC-AUC değeri ResNet50 için 0,86, MobileNetV3-Large için 0,78, temel CNN için 0,50 (rastgele düzeyi) "
  "bulunmuştur.")
p("Anahtar kelimeler: yangın tespiti, duman tespiti, transfer öğrenme, MobileNetV3, genelleme, Grad-CAM.",
  italic=True)

h("1. Giriş")
p("Orman yangınları ilk dakikalarda küçük bir alanda başlar ve bu aşamada fark edilirse daha kolay kontrol "
  "altına alınır. Sabit kamera görüntülerinin otomatik izlenmesi bir uyarı katmanı sağlayabilir; ancak bu "
  "çalışmada alarm süresi, yani yangının ne kadar erken fark edildiği ölçülmemiştir. Bu çalışmada problem görüntü sınıflandırma olarak ele alınmış ve şu üç soru "
  "sorulmuştur: (i) ön eğitimli derin ağlar klasik temel çizgiye ve sıfırdan eğitilen ağa göre ne kadar "
  "üstündür; (ii) hafif bir ağ büyük bir ağın başarısına yaklaşabilir mi; (iii) modeller eğitimde görülmeyen bir "
  "kaynağa ne ölçüde geneller?")

h("2. İlgili Çalışmalar")
p("FLAME veri setinde Xception ile ikili sınıflandırmada eğitim doğruluğu %96,79 iken test doğruluğu %76,23 "
  "olarak bildirilmiştir [1]. Joshi vd. aynı veride termal paletlerde %98–99'a ulaşmış, RGB görüntülerde ise en "
  "iyi tekli modelde %77'de kalmıştır [2]. D-Fire veri setini sunan çalışma YOLOv4 tabanlı nesne tespiti yapmış "
  "[4], ESFD-YOLOv8n ise D-Fire'da mAP@0,5 değerini %79,4 olarak bildirmiştir [3]. Kumar vd. drone uygulamaları "
  "için hafif mimarilerin daha büyük ağlara yakın segmentasyon başarısı verebildiğini göstermiştir [5]. Toulouse "
  "vd. piksel düzeyinde etiketli Corsican veri setini sunmuştur [6]. Bu çalışmaların görevleri (tespit, "
  "segmentasyon, ikili sınıflandırma) ve verileri farklı olduğundan sayısal sonuçları buradaki dört sınıflı "
  "sonuçlarla doğrudan karşılaştırılamaz. Dağılım dışı veride sinir ağlarının güven skorlarının davranışı için "
  "Hendrycks ve Gimpel [13] en büyük softmax olasılığına dayanan bir temel yöntem önermiştir; bu çalışmada "
  "dağılım dışı örnek tespiti yapılmamış, yalnızca farklı bir kaynakta başarım ölçülmüştür.")

h("3. Gereç ve Yöntem")
h("3.1. Veri setleri", 2)
p("Ana veri seti D-Fire'dır [7]. Algısal özeti (perceptual hash) aynı olan görüntülerden yalnızca biri tutulmuş, "
  "21.527 görüntüden 16.619'u kalmıştır; dosyaların bayt veya piksel düzeyinde aynı olduğu ayrıca "
  "doğrulanmamıştır. Aynı özet hem eğitimde hem testte varsa test kopyası korunmuştur. Eleme test bölmesinin "
  "kendi içindeki yinelemeleri de kapsadığından test 4.306 görüntüden 3.824'e inmiştir (482 görüntü); bu nedenle "
  "sonuçlar orijinal D-Fire testindeki sonuçlarla birebir karşılaştırılamaz. Görüntüler orijinal train/test "
  "ayrımında kalmış, eğitim bölmesinden sınıf oranları gözetilerek rastgele %15 doğrulama kümesi ayrılmıştır. "
  "Görüntü etiketleri kutu etiketlerinden türetilmiştir. Bağımsız test için AI For Mankind / HPWREN sürüm 1.0 "
  "(AFM; 744 görüntü, hepsi dumanlı) kullanılmıştır [8].")
p("AFM dumansız görüntü içermediğinden HPWREN Fire Ignition Library (FIgLib) [14] arşivinden negatif örnek "
  "alınmıştır: rastgele seçilen 150 renkli kamera dizisinin her birinden, dumanın ilk göründüğü andan en az 10 "
  "dakika önceki 5 kare (toplam 750). Bu karelerin dumansız olduğu arşivin zaman etiketine dayanmaktadır; tek "
  "tek elle doğrulanmamıştır. Data courtesy of HPWREN, University of California San Diego "
  "(https://www.hpwren.ucsd.edu/), CC BY-NC 4.0. HPWREN data are not intended to be used as a decision-making "
  "tool, or as a replacement for such tools.")
table([["Bölme", "yok", "yangın", "duman", "ikisi", "Toplam"],
       ["Eğitim", "4.420", "594", "2.947", "2.914", "10.875"],
       ["Doğrulama", "780", "105", "520", "515", "1.920"],
       ["Test", "1.699", "200", "1.059", "866", "3.824"]], "D-Fire bölmelerinde sınıf sayıları")
h("3.2. Ön işleme", 2)
p("Görüntüler RGB'ye çevrilip en-boy oranı korunmadan 224×224 piksele boyutlandırılmış ve ImageNet "
  "istatistikleriyle normalize edilmiştir. Yalnızca eğitimde yatay çevirme, ±10° döndürme, %5'e kadar öteleme, "
  "%90–110 ölçekleme ve renk değişimi uygulanmıştır.")
h("3.3. Modeller ve eğitim", 2)
p("Klasik modeller HSV histogramı, kanal istatistikleri ve LBP doku özelliklerinden oluşan 48 boyutlu vektörle "
  "eğitilmiştir (SVM-RBF, C=10; Random Forest, 300 ağaç). Temel CNN dört evrişim bloğundan oluşur ve sıfırdan "
  "eğitilmiştir. ResNet50 [10] ve MobileNetV3-Large [11] ImageNet ağırlıklarıyla başlatılıp tüm katmanlarıyla "
  "ince ayar yapılmıştır. Derin modellerin iki sigmoid çıktısı vardır (yangın var/yok, duman var/yok); dört sınıf "
  "bu çıktılardan türetilir. Pozitif örnek ağırlıklı ikili çapraz entropi, AdamW (öğrenme hızı 3×10⁻⁴, ağırlık "
  "sönümü 10⁻⁴), kosinüs çizelgesi, yığın boyutu 64 ve 20 epoch kullanılmıştır. Her model 0, 1 ve 2 tohumlarıyla "
  "eğitilmiş, doğrulama makro-F1'i en yüksek epoch seçilmiştir. Eğitim Google Colab'de NVIDIA T4 GPU üzerinde karma hassasiyetle "
  "yapılmıştır.")
h("3.4. Değerlendirme", 2)
p("Ana ölçüt dört sınıflı makro-F1'dir. Ayrıca doğruluk, sınıf başına duyarlılık, yangın ve duman çıktıları için "
  "kesinlik, duyarlılık, F1 ve ROC-AUC raporlanmıştır. Karar eşikleri doğrulama kümesinde her çıktının F1 "
  "değerini en yükseğe çıkaracak biçimde seçilmiştir; aksi belirtilmedikçe derin model sonuçları bu eşiklerle "
  "verilir. ± değerleri üç tohumun standart sapmasıdır. Klasik modeller tek kez çalıştırılmıştır. Model "
  "kararlarının görsel incelemesi için Grad-CAM [12] kullanılmıştır. Çıkarım süresi tek görüntülük yığınla aynı "
  "ortamda ölçülmüştür.")
p("Yalnızca aynı özetli görüntüler elendiği için test kümesindeki 3.824 görüntünün 1.447'sinin (%38) eğitim veya "
  "doğrulamada özet Hamming uzaklığı 4 ve altında olan bir komşusu vardır (8 ve altında: 1.834). Faz 1'deki "
  "“sızıntısız” nitelemesi bu nedenle fazla güçlüdür. Bunun etkisini ölçmek için, özet Hamming uzaklığı 4 (veya 8) ve "
  "altında benzeri olan test görüntüleri çıkarılarak metrikler yeniden hesaplanmıştır; modeller yeniden "
  "eğitilmemiştir.")

h("4. Bulgular")
h("4.1. Genel karşılaştırma", 2)
table(T_MAIN, "Test kümesi sonuçları (n = 3.824)")
p("Ön eğitimli iki ağ diğer yöntemlerden belirgin biçimde üstündür ve D-Fire testinde birbirine çok yakındır. Sıfırdan eğitilen "
  "temel CNN, makro-F1'de Random Forest'ın gerisinde kalmıştır. Temel CNN'in eğitim kaybı ve doğrulama makro-F1'i "
  "20. epoch'ta hâlâ iyileşmekteydi (Şekil 2); daha uzun eğitimle sonucun değişip değişmeyeceği sınanmamıştır.")
h("4.2. Sınıf bazında sonuçlar", 2)
table(T_CLASS, "Dört sınıfın duyarlılıkları")
figure(FIG / "confusion_matrices.png", "Karışıklık matrisleri (üç tohumun ortalaması, doğrulama eşikleri)")
p("En zor sınıf yalnız yangındır (testte 200 örnek). Güçlü modellerde bu görüntülerin yaklaşık %20'si “ikisi” "
  "sınıfına atanmıştır: alev yakalanmakta, ancak ayrıca duman da bildirilmektedir. Bu sınıfta SVM'in duyarlılığı "
  "(0,780) derin modellerden yüksektir; fakat SVM diğer sınıflarda çok daha fazla hata yapmaktadır.")
table(T_BIN, "Yangın ve duman çıktıları ayrı ayrı (ikili ölçütler)")
p("“Görüntüde yangın var mı?” sorusunda güçlü modellerin duyarlılığı yaklaşık 0,95'tir. Bu değer yalnız yangın "
  "sınıfının duyarlılığından farklı bir ölçüdür ve onunla karıştırılmamalıdır.")
figure(FIG / "training_curves.png", "Eğitim kaybı ve doğrulama makro-F1 eğrileri")
figure(FIG / "roc_pr_curves.png", "ROC ve kesinlik–duyarlılık eğrileri (tohum 0)", 14)
h("4.3. Eşik seçiminin etkisi", 2)
table(T_THR, "Sabit ve doğrulamada seçilen eşiklerle makro-F1")
p("D-Fire testinde eşik seçimi güçlü modellerin makro-F1'ini neredeyse değiştirmemiş, temel CNN'inkini "
  "düşürmüştür. Eşikler her çıktının ikili F1'ine göre seçildiğinden dört sınıflı makro-F1'in artması beklenmek "
  "zorunda değildir. Seçilen eşikler tohumdan tohuma belirgin biçimde değişmiştir (örneğin MobileNetV3 duman "
  "çıktısında 0,10–0,39).")
h("4.4. Benzer karelerin etkisi", 2)
table(T_CLEAN, "Eğitim/doğrulamada benzeri olan test görüntüleri çıkarıldığında sonuçlar")
p("Güçlü modellerde doğruluk yaklaşık 0,5–1,5 puan, makro-F1 yaklaşık 2–3 puan düşmüştür. Temel CNN'de düşüş "
  "görülmemiştir. Model sıralaması büyük ölçüde korunmuştur; MobileNetV3 ile ResNet50 arasındaki küçük fark tohum "
  "değişkenliği düzeyindedir. Alt kümelerin sınıf dağılımı tüm testten farklı olabileceğinden farkın tamamı "
  "sızıntıya bağlanamaz.")
h("4.5. Bağımsız veriyle genelleme", 2)
table(T_AFM, "AFM (n = 744) üzerinde duman duyarlılığı")
p("Tüm modellerde duman duyarlılığı bağımsız kaynakta düşmüştür. İki güçlü ağın D-Fire'daki yakınlığı AFM'de "
  "aynı açıklıkta değildir: 0,5 eşiğinde ResNet50 (0,762 ± 0,077) MobileNetV3'ten (0,617 ± 0,041) belirgin "
  "biçimde yüksektir; doğrulama eşiğinde ortalamalar yaklaşır (0,782 ve 0,774). Bu yakınlık MobileNetV3'te iki "
  "tohumda çok düşük seçilen duman eşiklerine (0,15 ve 0,10) dayanmaktadır (Tablo 8). Yangın alarmı neredeyse "
  "sıfırdır. Düşük eşiğin bedeli aşağıda dumansız karelerle ölçülmüştür.")
table(T_AFM_SEED, "AFM duman duyarlılığı, tohum bazında")
p("Tablo 9'da AFM kareleri pozitif, FIgLib kareleri negatif kabul edilmiştir. ResNet50 sıralama başarımında "
  "(AUC) öndedir. MobileNetV3'te doğrulama eşiği duyarlılığı yükseltirken dumansız karelerde yanlış alarmı "
  "yaklaşık %21'den %39'a çıkarmıştır; yani Tablo 7'deki iyileşme bedelsiz değildir. Temel CNN'in AUC değeri "
  "0,50'dir: bu veride dumanlı ve dumansız kareleri ayıramamaktadır, dolayısıyla AFM'deki duyarlılığı tek başına "
  "bir başarı göstergesi değildir. Kesinlik 744 pozitif / 750 negatif oranına aittir; sahada dumanlı kareler çok "
  "daha seyrek olacağından kesinlik çok daha düşük olur. Negatiflerin yaklaşık %10'u gece karesidir (AFM'de "
  "gece yoktur); bunlar çıkarıldığında AUC değerleri az değişmiştir. İki küme farklı dizilerden, yıllardan ve "
  "çözünürlüklerden geldiği için AUC bu farklardan da etkilenebilir.")
table(T_NEG, "Dumansız HPWREN kareleriyle duman ölçütleri (744 pozitif, 750 negatif; üç tohum ortalaması)")
h("4.6. Grad-CAM ve hata incelemesi", 2)
figure(FIG / "gradcam_mobilenetv3_seed0.png",
       "MobileNetV3 (tohum 0) için Grad-CAM; örnekler en emin doğru ve yanlış tahminlerden seçilmiştir", 12.5)
p("Gösterilen doğru tahminlerde ısı haritası çoğunlukla alev veya duman bölgesinde yoğunlaşmaktadır. Her harita "
  "kendi en büyük değerine göre ölçeklendiğinden, sınıf olasılığı sıfıra yakın olsa bile kırmızı bir bölge "
  "görünür; kaçırılan örneklerdeki haritalar bu nedenle ihtiyatla yorumlanmalıdır. Gösterilen yanlış "
  "alarmlardan biri süs ışıklarının yangın sanılmasıdır. “Yanlış alarm” görünen bazı örneklerde alev veya duman "
  "gözle seçilebilmektedir; bu, etiket gürültüsüne işaret eder. Kaçırılan örnekler arasında uzak ya da gökyüzüyle "
  "karışan duman sütunları ve alaca karanlık sahneleri vardır. Bu inceleme az sayıda, bilerek seçilmiş örneğe dayanır ve nicel bir sonuç değildir.")

h("5. Tartışma")
p("Ön eğitimli ağlar ile diğer yöntemler arasındaki büyük fark, transfer öğrenmenin bu veri boyutunda önemli "
  "olduğunu düşündürmektedir; ancak temel CNN'in mimarisi de farklı olduğundan farkın tamamı ön eğitime "
  "atfedilemez. MobileNetV3-Large, ResNet50 ile benzer başarıyı daha az parametre ve daha kısa çıkarım süresiyle "
  "sağladığı için kısıtlı cihazlar açısından bir adaydır; ancak bağımsız testte sabit eşikte ResNet50'nin "
  "gerisinde kalmıştır (AUC 0,78 ve 0,86). Süreler yalnızca Colab T4 GPU'sunda ölçülmüştür; drone veya uç cihaz üzerindeki hız "
  "sınanmamıştır.")
p("Dumansız HPWREN karelerindeki yanlış alarm oranları (Tablo 9) D-Fire testindekinden çok yüksektir; bu "
  "haliyle hiçbir model insan denetimi olmadan alarm sistemi olarak kullanılamaz.")
p(f"MobileNetV3-Large, D-Fire testinde alevsiz ve dumansız görüntülerin yaklaşık %{tr(FA_MNV3, 1)}'sında alarm "
  "vermiştir. Varsayımsal olarak dakikada bir kare işleyen tek bir kamera günde 1.440 kare üretir; oran aynen "
  "korunsaydı bu, günde yaklaşık 50 yanlış alarm demek olurdu. Sahadaki kareler birbirine bağımlı ve dağılımı "
  "farklı olacağından bu bir tahmin değil, ölçek göstergesidir.")
p("Bağımsız testteki düşüş çalışmanın en önemli bulgusudur. Olası nedenler arasında AFM'deki uzak ve küçük duman "
  "(medyan kutu alanı %1,65), iki kaynak arasındaki parlaklık ve kamera açısı farkı ve 224×224 boyutlandırmada "
  "ayrıntı kaybı sayılabilir. Bu nedenler ayrı deneylerle sınanmamıştır.")
p("Faz 1'de, yangın duyarlılığı zayıf kalırsa FLAME yangın görüntülerinin eğitime eklenmesi planlanmıştı. "
  "Güçlü modellerde yangın var/yok duyarlılığı yaklaşık 0,95 olduğu için bu ek deney yapılmamıştır. Buna karşılık "
  "yalnız yangın sınıfının duyarlılığı 0,72–0,75'te kalmıştır; hataların bir bölümü bu görüntülere ayrıca duman "
  "denmesidir ve bu sınıf açık bir iyileştirme alanıdır. Faz 1'de planlanan 320–384 piksel giriş çözünürlüğü "
  "deneyi de yapılmamıştır.")
p("Literatürdeki çalışmaların görev, veri ve ölçütleri farklı olduğundan Tablo 10 bir sıralama değildir. Ortak "
  "gözlem, farklı kamera veya kaynaktan gelen testte başarımın daha düşük olabildiğidir; FLAME'deki farklı drone "
  "testi [1, 2] ve buradaki AFM sonucu bu yöndedir.")
table(T_LIT, "İlgili çalışmalarla bağlam (doğrudan karşılaştırılamaz)")
h("5.1. Sınırlılıklar", 2)
bullets(["Yalnız yangın sınıfı küçüktür (testte 200 görüntü).",
         "Sahne kimliği olmadığı için sahne düzeyinde bölme yapılamamıştır; benzer kareler bölmeler arasında kalmıştır.",
         "Doğrulama kümesi eğitimden rastgele ayrıldığı için benzer kareler içerebilir; epoch ve eşik seçimi "
         "bundan etkilenmiş olabilir.",
         "Giriş çözünürlüğü yalnızca 224×224 olarak denenmiştir.",
         "Alarm süresi ve uç cihaz hızı ölçülmemiştir.",
         "Etiketlerde gürültü gözlenmiştir.",
         "Bağımsız test yalnızca duman çıktısını ölçebilmektedir; negatifler ayrı bir arşivden seçilmiş ve elle "
         "doğrulanmamıştır.",
         "D-Fire'ın kaynakları arasında HPWREN de vardır; eğitim verisiyle benzerlik taraması henüz yapılmamıştır.",
         "D-Fire ağırlıklı olarak yer kamerası görüntülerinden oluşur; sonuçlar drone görüntülerine "
         "doğrudan genellenemez.",
         "Hiperparametre araması yapılmamış ve yalnızca üç tohum kullanılmıştır."])

h("6. Sonuç")
p("D-Fire üzerinde ön eğitimli MobileNetV3-Large ve ResNet50 yaklaşık 0,89 makro-F1 ile en iyi sonuçları "
  "vermiştir. Hafif model D-Fire testinde büyük modele yakın başarı sağlamıştır. Buna karşın bağımsız kaynakta duman duyarlılığının "
  "belirgin biçimde düşmesi, sistem sahaya alınmadan önce hedef kameralardan toplanan veriyle (dumansız örnekler "
  "dahil) sınanması gerektiğini göstermektedir. Gelecek çalışmalar için daha yüksek giriş çözünürlüğü, farklı "
  "kaynaklardan eğitim verisi, bulut ve sis gibi zor negatifler ve nesne tespiti yaklaşımı önerilir.")

h("Kaynakça")
for ref in [
    "[1] Shamsoshoara, A., Afghah, F., Razi, A., Zheng, L., Fulé, P. Z., & Blasch, E. (2021). Aerial imagery pile burn detection using deep learning: The FLAME dataset. Computer Networks, 193, 108001. https://doi.org/10.1016/j.comnet.2021.108001",
    "[2] Joshi, D. D., Kumar, S., Patil, S., Kamat, P., Kolhar, S., & Kotecha, K. (2024). Deep learning with ensemble approach for early pile fire detection using aerial images. Frontiers in Environmental Science, 12. https://doi.org/10.3389/fenvs.2024.1440396",
    "[3] Mamadaliev, D., Touko, P. L. M., Kim, J., & Kim, S. (2024). ESFD-YOLOv8n: Early smoke and fire detection method based on an improved YOLOv8n model. Fire, 7(9), 303. https://doi.org/10.3390/fire7090303",
    "[4] de Venâncio, P. V. A. B., Lisboa, A. C., & Barbosa, A. V. (2022). An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices. Neural Computing and Applications, 34, 15349–15368. https://doi.org/10.1007/s00521-022-07467-z",
    "[5] Kumar, A., Perrusquía, A., Al-Rubaye, S., & Guo, W. (2024). Wildfire and smoke early detection for drone applications: A light-weight deep learning approach. Engineering Applications of Artificial Intelligence, 136, 108977. https://doi.org/10.1016/j.engappai.2024.108977",
    "[6] Toulouse, T., Rossi, L., Campana, A., Celik, T., & Akhloufi, M. A. (2017). Computer vision for wildfire research: An evolving image dataset for processing and analysis. Fire Safety Journal, 92, 188–194. https://doi.org/10.1016/j.firesaf.2017.06.012",
    "[7] D-Fire veri seti (GAIA). https://github.com/gaia-solutions-on-demand/DFireDataset",
    "[8] AI For Mankind & HPWREN. Open Wildfire Smoke Datasets, sürüm 1.0 (CC BY-NC-SA 4.0). https://github.com/aiformankind/wildfire-smoke-dataset",
    "[9] FLAME veri seti (IEEE DataPort). https://ieee-dataport.org/open-access/flame-dataset-aerial-imagery-pile-burn-detection-using-drones-uavs",
    "[10] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR, 770–778.",
    "[11] Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., et al. (2019). Searching for MobileNetV3. ICCV, 1314–1324.",
    "[12] Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV, 618–626.",
    "[13] Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. ICLR. https://arxiv.org/abs/1610.02136",
    "[14] Dewangan, A., et al. (2022). FIgLib & SmokeyNet: Dataset and deep learning model for real-time wildland fire smoke detection. Remote Sensing, 14(4), 1007.",
]:
    p(ref, WD_ALIGN_PARAGRAPH.LEFT, size=9.5)
doc.save(OUT / "Faz2_Raporu.docx")

# ---------------- sunum (Faz 1 şablonu) ----------------
prs = Presentation(OUT / "Faz1_Sunum.pptx")
for sid in list(prs.slides._sldIdLst):
    prs.part.drop_rel(sid.get(qn("r:id")))
    prs.slides._sldIdLst.remove(sid)
layout = {l.name: l for l in prs.slide_layouts}
# Faz 1'deki metin biçimini (yazı tipi/renk) korumak için örnek slayt
ref_prs = Presentation(OUT / "Faz1_Sunum.pptx")
ref_run = ref_prs.slides[11].shapes[3].text_frame.paragraphs[0].runs[0]


def style(run, size, model=ref_run):
    src = model._r.find(qn("a:rPr"))
    if src is not None:
        old = run._r.find(qn("a:rPr"))
        if old is not None:
            run._r.remove(old)
        run._r.insert(0, copy.deepcopy(src))
    if size:
        run.font.size = PPt(size)


def clone(s, shape, value):
    """Faz 1 slaytındaki metin kutusunu biçimiyle kopyalayıp metnini değiştirir."""
    el = copy.deepcopy(shape._element)
    s.shapes._spTree.append(el)
    runs_ = list(el.iter(qn("a:r")))
    if not runs_:  # slayt numarası alanı: kendiliğinden güncellenir
        return
    runs_[0].find(qn("a:t")).text = value
    for extra in runs_[1:]:
        extra.getparent().remove(extra)


def slide(title):
    s = prs.slides.add_slide(layout["ICERIK"])
    clone(s, ref_prs.slides[11].shapes[0], title)
    clone(s, ref_prs.slides[11].shapes[-1], str(len(prs.slides)))
    return s


def text(s, lines, x, y, w, hgt, size=16):
    tf = s.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(hgt)).text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = PPt(8)
        run = par.add_run()
        run.text = line
        style(run, size)


def stable(s, rows, y, size=12, widths=None):
    W = 8229600
    t = s.shapes.add_table(len(rows), len(rows[0]), Emu(457200), Emu(y), Emu(W), Emu(300000 * len(rows))).table
    widths = widths or [1] * len(rows[0])
    for j, w in enumerate(widths):
        t.columns[j].width = Emu(int(W * w / sum(widths)))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            t.cell(i, j).text = v
            t.cell(i, j).text_frame.paragraphs[0].runs[0].font.size = PPt(size)


def picture(s, path, y, max_h, x=457200, max_w=8229600):
    pic = s.shapes.add_picture(str(path), Emu(x), Emu(y), width=Emu(max_w))
    if pic.height > max_h:
        ratio = max_h / pic.height
        pic.width, pic.height = Emu(int(pic.width * ratio)), Emu(max_h)
        pic.left = Emu(x + (max_w - pic.width) // 2)


def cover(source, values):
    s = prs.slides.add_slide(layout["BASLIK"])
    for shape, value in zip(source.shapes, values):
        clone(s, shape, value)


cover(ref_prs.slides[0], ["Derin Öğrenme Tabanlı Orman Yangını ve Duman Tespiti",
                          "Uygulamalı Yapay Zeka Dersi — Dönem Projesi, 2. Faz Sonuç Sunumu", "Nursima Erkoç"])

s = slide("Problem ve sorular")
text(s, ["Görüntüyü dört sınıfa ayırmak: yok, yangın, duman, ikisi",
         "1. Ön eğitimli ağlar klasik ML ve sıfırdan CNN'den ne kadar iyi?",
         "2. Hafif ağ büyük ağa yaklaşabilir mi?",
         "3. Modeller görmedikleri bir kaynağa geneller mi?"], 457200, 1280000, 8229600, 3000000, 20)
s = slide("Veri ve yöntem")
text(s, ["D-Fire: 16.619 görüntü (eğitim 10.875 · doğrulama 1.920 · test 3.824)",
         "AI For Mankind: 744 dumanlı görüntü, yalnızca bağımsız test",
         "SVM, Random Forest, temel CNN, MobileNetV3-L, ResNet50",
         "Çok etiketli çıktı: yangın var/yok + duman var/yok",
         "20 epoch, 3 tohum; eşikler doğrulama kümesinde seçildi"], 457200, 1280000, 8229600, 3200000, 20)
s = slide("Ana sonuçlar (D-Fire test)")
stable(s, T_MAIN, 1250000, 13, [2, 2, 2, 1.4, 1.4])
text(s, ["D-Fire testinde MobileNetV3 ≈ ResNet50; yaklaşık 5,6 kat daha az parametre"], 457200, 3950000, 8229600, 500000, 18)
s = slide("En zor sınıf: yalnız yangın")
picture(s, FIG / "confusion_matrices.png", 1150000, 2700000)
text(s, ["Güçlü modeller yalnız yangın görüntülerinin ~%20'sine “ikisi” diyor.",
         "“Yangın var mı?” duyarlılığı ~0,95; yalnız yangın sınıfı duyarlılığı ~0,72–0,75."],
     457200, 3950000, 8229600, 800000, 15)
s = slide("Eğitim süreci")
picture(s, FIG / "training_curves.png", 1150000, 2900000)
text(s, ["Temel CNN 20. epoch'ta hâlâ iyileşiyordu."], 457200, 4200000, 8229600, 450000, 15)
s = slide("Benzer karelerin etkisi")
stable(s, [T_CLEAN[0]] + [r for r in T_CLEAN[1:] if "> 8" not in r[1]], 1250000, 13, [2, 2.4, 1, 2, 2])
text(s, ["Testin %38'inin train/val'de benzeri var. Güçlü modellerde makro-F1 ~2–3 puan düşüyor."],
     457200, 3700000, 8229600, 500000, 16)
s = slide("Bağımsız test: başarı düşüyor")
stable(s, T_AFM, 1250000, 12, [2, 2, 2, 2, 1.6])
text(s, ["D-Fire ~0,96 → AFM (MNv3 / ResNet50): eşik 0,5'te 0,62 / 0,76; val eşiğinde 0,77 / 0,78",
         "Düşen duyarlılığın yanında yanlış alarm da önemli (sonraki slayt)"], 457200, 2900000, 8229600, 1100000, 18)
s = slide("Dumansız karelerle test (HPWREN)")
stable(s, T_NEG, 1250000, 12, [2, 1.2, 1.5, 1.4, 1.3, 1.6, 1.5])
text(s, ["744 dumanlı (AFM) + 750 tutuşma öncesi kare",
         "AUC: ResNet50 0,86 · MobileNetV3 0,78 · temel CNN 0,50 (rastgele)",
         "Yanlış alarm yüksek: insan denetimi olmadan kullanılamaz",
         "Veri: HPWREN, UC San Diego (CC BY-NC 4.0)"], 457200, 2900000, 8229600, 1900000, 17)
s = slide("Model nereye bakıyor? (Grad-CAM)")
picture(s, FIG / "gradcam_mobilenetv3_seed0.png", 1050000, 3800000, 457200, 3600000)
text(s, ["Doğru örneklerde odak çoğunlukla alev veya dumanda",
         "Süs ışıkları yangın sanılabiliyor",
         "Uzak / gökyüzüyle karışan duman kaçabiliyor",
         "Bazı etiketler hatalı görünüyor",
         "Olasılık ≈ 0 olsa da harita kırmızı bölge gösterir"], 4450000, 1400000, 4200000, 3000000, 17)
s = slide("Sonuç ve sınırlılıklar")
text(s, ["Hafif aday: MobileNetV3-Large; bağımsız testte ResNet50 daha iyi (AUC 0,86 / 0,78)",
         "Aynı kaynaktan test, saha başarısını fazla gösterebilir",
         "Sınırlılıklar: küçük yangın sınıfı, etiket gürültüsü, sahne düzeyinde bölme yok, 3 tohum, yalnız 224 px",
         "Sonraki adım: yüksek çözünürlük, çok kaynaklı eğitim, bulut/sis negatifleri, nesne tespiti"],
     457200, 1280000, 8229600, 3200000, 20)
cover(ref_prs.slides[12], ["Teşekkürler", "Kod ve raporlar: github.com/NursimaErkoc/yangin_tespit"])
prs.save(OUT / "Faz2_Sunum.pptx")
print("tamam", counter, len(prs.slides), "slayt")
