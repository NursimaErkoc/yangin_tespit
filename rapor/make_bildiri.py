"""Faz 2 final raporunu dersin IEEE (TUAC) bildiri şablonuna yazar.

Gerekli: python-docx, numpy.   python -X utf8 rapor/make_bildiri.py   (PDF, Word'den dışa aktarılır)
Metinde [@anahtar] kaynak, #T:ad# tablo, #F:ad# şekil numarasına çevrilir.
"""
import copy
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from ortak import *  # noqa: F401,F403

YAZAR = ([f"{KISI['ad']} ({KISI['no']})", KISI["bolum"], KISI["universite"], KISI["sehir"], KISI["eposta"]]
         if KISI else ["Yazar bilgisi gizlenmiştir"])
HOCA = f" ({KISI['hoca']})" if KISI else ""

EDA = RES / "eda"
COL_CM, FULL_CM = 8.8, 18.2

# ---------------- numaralar ----------------
TABLES = ["lit_ozet", "veri", "arch", "param", "main", "class", "bin", "thr", "clean", "afm", "seed", "neg", "lit"]
FIGS = ["akis", "ornek", "kutu", "kaynak", "mimari", "egitim", "cm", "roc", "gradcam"]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV"]
made_t, made_f, cited = [], [], []

REFS = {
    "flame": 'A. Shamsoshoara, F. Afghah, A. Razi, L. Zheng, P. Z. Fulé, and E. Blasch, "Aerial imagery pile burn detection using deep learning: The FLAME dataset," Computer Networks, vol. 193, art. 108001, 2021, doi: 10.1016/j.comnet.2021.108001.',
    "joshi": 'D. D. Joshi, S. Kumar, S. Patil, P. Kamat, S. Kolhar, and K. Kotecha, "Deep learning with ensemble approach for early pile fire detection using aerial images," Frontiers in Environmental Science, vol. 12, 2024, doi: 10.3389/fenvs.2024.1440396.',
    "esfd": 'D. Mamadaliev, P. L. M. Touko, J. Kim, and S. Kim, "ESFD-YOLOv8n: Early smoke and fire detection method based on an improved YOLOv8n model," Fire, vol. 7, no. 9, art. 303, 2024, doi: 10.3390/fire7090303.',
    "venancio": 'P. V. A. B. de Venâncio, A. C. Lisboa, and A. V. Barbosa, "An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices," Neural Computing and Applications, vol. 34, pp. 15349-15368, 2022, doi: 10.1007/s00521-022-07467-z.',
    "kumar": 'A. Kumar, A. Perrusquía, S. Al-Rubaye, and W. Guo, "Wildfire and smoke early detection for drone applications: A light-weight deep learning approach," Engineering Applications of Artificial Intelligence, vol. 136, art. 108977, 2024, doi: 10.1016/j.engappai.2024.108977.',
    "toulouse": 'T. Toulouse, L. Rossi, A. Campana, T. Celik, and M. A. Akhloufi, "Computer vision for wildfire research: An evolving image dataset for processing and analysis," Fire Safety Journal, vol. 92, pp. 188-194, 2017, doi: 10.1016/j.firesaf.2017.06.012.',
    "safak": 'E. Şafak and N. Barışçı, "Derin öğrenme kullanılarak mobil cihazlar için gerçek zamanlı yangın ve duman tespiti," Gazi Üniversitesi Mühendislik Mimarlık Fakültesi Dergisi, vol. 38, no. 4, pp. 2179-2190, 2023, doi: 10.17341/gazimmfd.1041091.',
    "ood": 'D. Hendrycks and K. Gimpel, "A baseline for detecting misclassified and out-of-distribution examples in neural networks," in Proc. ICLR, 2017.',
    "dfire": 'GAIA, "D-Fire: an image data set for fire and smoke detection." [Çevrimiçi]. Erişim: https://github.com/gaia-solutions-on-demand/DFireDataset',
    "afm": 'AI For Mankind and HPWREN, "Open wildfire smoke datasets," sürüm 1.0, CC BY-NC-SA 4.0. [Çevrimiçi]. Erişim: https://github.com/aiformankind/wildfire-smoke-dataset',
    "figlib": 'A. Dewangan et al., "FIgLib & SmokeyNet: Dataset and deep learning model for real-time wildland fire smoke detection," Remote Sensing, vol. 14, no. 4, art. 1007, 2022.',
    "resnet": 'K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. CVPR, 2016, pp. 770-778.',
    "mnv3": 'A. Howard et al., "Searching for MobileNetV3," in Proc. ICCV, 2019, pp. 1314-1324.',
    "gradcam": 'R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in Proc. ICCV, 2017, pp. 618-626.',
}


def fmt(text):
    def cite(m):
        out = []
        for k in m.group(1).split(","):
            assert k in REFS, k
            if k not in cited:
                cited.append(k)
            out.append(f"[{cited.index(k) + 1}]")
        return ", ".join(out)

    text = re.sub(r"\[@([a-z0-9,]+)\]", cite, text)
    text = re.sub(r"#T:(\w+)#", lambda m: f"Tablo {ROMAN[TABLES.index(m.group(1))]}", text)
    return re.sub(r"#F:(\w+)#", lambda m: f"Şekil {FIGS.index(m.group(1)) + 1}", text)


# ---------------- şablon ----------------
doc = Document(OUT / "rapor_sablonu.docx")
body = doc.element.body
els = list(body.iterchildren())
FINAL_SECT = els[-1]


def ppr_of(i):
    pr = copy.deepcopy(els[i].find(qn("w:pPr")))
    for x in pr.findall(qn("w:sectPr")) + pr.findall(qn("w:rPr")):
        pr.remove(x)
    return pr


PROTO = {"Heading 1": ppr_of(12), "Heading 2": ppr_of(15), "bullet list": ppr_of(25),
         "figure caption": ppr_of(44), "table head": ppr_of(45), "Reference": ppr_of(53)}
for pr in (PROTO["figure caption"],):
    for tag in ("w:ind", "w:spacing"):
        for x in pr.findall(qn(tag)):
            pr.remove(x)


def set_text(el, text):
    """Paragrafın biçimini koruyup tüm metnini ilk çalışmaya (run) yazar."""
    runs_ = el.findall(qn("w:r"))
    rpr = runs_[0].find(qn("w:rPr")) if runs_ else None
    for child in list(el):
        if child.tag != qn("w:pPr"):
            el.remove(child)
    r = OxmlElement("w:r")
    if rpr is not None:
        r.append(copy.deepcopy(rpr))
    for i, line in enumerate(text.split("\n")):
        if i:
            r.append(OxmlElement("w:br"))
        t = OxmlElement("w:t")
        t.text = line
        t.set(qn("xml:space"), "preserve")
        r.append(t)
    el.append(r)


set_text(els[0], "Derin Öğrenme Tabanlı Orman Yangını ve Duman Tespiti")
set_text(els[1], "Deep Learning Based Forest Fire and Smoke Detection")
set_text(els[3], "\n".join(YAZAR))
for el in (els[4], els[5]):
    body.remove(el)
# yazar bölümü: 3 sütun yerine tek sütun
cols = els[7].find(qn("w:pPr")).find(qn("w:sectPr")).find(qn("w:cols"))
for child in list(cols):
    cols.remove(child)
cols.set(qn("w:num"), "1")
cols.attrib.pop(qn("w:equalWidth"), None)
for el in els[8:-1]:
    body.remove(el)


def p(text, style="Body Text", align=None, bold_prefix=None):
    par = doc.add_paragraph(style=style)
    if style in PROTO:
        par._p.remove(par._p.pPr)
        par._p.insert(0, copy.deepcopy(PROTO[style]))
    if bold_prefix:
        par.add_run(bold_prefix).bold = True
    par.add_run(fmt(text))
    if align is not None:
        par.alignment = align
    return par


def h1(text):
    p(text, "Heading 1")


def h2(text):
    p(text, "Heading 2")


def bullets(items):
    for item in items:
        p(item, "bullet list")


def section_break(num_cols):
    """Önceki içeriği num_cols sütunlu sürekli bölüm olarak kapatır."""
    sect = copy.deepcopy(FINAL_SECT)
    c = sect.find(qn("w:cols"))
    c.set(qn("w:num"), str(num_cols))
    par = doc.add_paragraph()
    par.paragraph_format.space_after = Pt(0)
    par.paragraph_format.space_before = Pt(0)
    par.paragraph_format.line_spacing = Pt(2)
    par._p.get_or_add_pPr().append(sect)


def borders(tbl):
    pr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "000000")):
            e.set(qn(f"w:{k}"), v)
        b.append(e)
    pr.append(b)


def table(key, rows, caption, widths=None, wide=False, size=None):
    assert TABLES[len(made_t)] == key, (key, made_t)
    made_t.append(key)
    if wide:
        section_break(2)
    cap = p(caption, "table head")
    cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    borders(t)
    total = FULL_CM if wide else COL_CM
    widths = widths or [1] * len(rows[0])
    for i, row in enumerate(rows):
        tr_pr = t.rows[i]._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(total * widths[j] / sum(widths))
            cell.text = fmt(v)
            par = cell.paragraphs[0]
            par.style = doc.styles["table col head" if i == 0 else "table copy"]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 or j else WD_ALIGN_PARAGRAPH.LEFT
            par.paragraph_format.keep_with_next = i < len(rows) - 1
            if size:
                par.runs[0].font.size = Pt(size)
    for j, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(Cm(total * widths[j] / sum(widths)) / 635)))
    if wide:
        section_break(1)
    else:
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.line_spacing = Pt(6)


def figure(key, path, caption, width=None, wide=False):
    assert FIGS[len(made_f)] == key, (key, made_f)
    made_f.append(key)
    if wide:
        section_break(2)
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.keep_with_next = True
    par.paragraph_format.line_spacing = 1.0
    par.add_run().add_picture(str(path), width=Cm(width or (FULL_CM if wide else COL_CM)))
    p(" " + caption, "figure caption")
    if wide:
        section_break(1)


def equation(text):
    # şablonun "equation" stili Symbol yazı tipi kullanır; düz metin bozulmasın diye yazı tipi açıkça verilir
    run = p(text, "equation", WD_ALIGN_PARAGRAPH.CENTER).runs[0]
    fonts = run._r.get_or_add_rPr().get_or_add_rFonts()
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(k), "Times New Roman")


def mean(m, get):
    return tr(np.mean(col(m, get)))


F1 = {m: mean(m, lambda t: t["macro_f1"]) for m in MODELS}

# ---------------- özet ----------------
p(fmt("Açık alan görüntülerinde yangın ve dumanın otomatik tespiti için beş model aynı veri bölmesi üzerinde "
      "karşılaştırılmıştır: destek vektör makinesi, rastgele orman, sıfırdan eğitilen bir evrişimli sinir ağı ile "
      "ImageNet ön eğitimli MobileNetV3-Large ve ResNet50. D-Fire veri seti yinelenen görüntülerden arındırılmış ve "
      "her görüntü yok, yangın, duman veya ikisi sınıflarından birine atanmıştır. Derin modeller iki bağımsız "
      "çıktıyla ve üçer rastgele tohumla eğitilmiştir. 3.824 görüntülük testte MobileNetV3-Large ve ResNet50 "
      f"sırasıyla {F1['mobilenetv3']} ve {F1['resnet50']} makro-F1 elde etmiştir. Eğitimde hiç kullanılmayan "
      "kamera görüntülerinde ise başarım belirgin biçimde düşmüş; dumanlı ve dumansız kareleri ayırmada eğri altı "
      "alan ResNet50 için 0,86, MobileNetV3-Large için 0,78 ve temel ağ için 0,50 bulunmuştur. Sonuçlar, aynı "
      "kaynaktan ayrılan test kümesinin sahadaki başarımı olduğundan yüksek gösterebileceğine işaret etmektedir."),
  "Abstract", bold_prefix="Özetçe—")
p("yangın tespiti; duman tespiti; derin öğrenme; transfer öğrenme; genelleme.", "key words",
  bold_prefix="Anahtar Kelimeler — ")
p("Five models for automatic fire and smoke detection in outdoor images are compared on the same data split: a "
  "support vector machine, a random forest, a convolutional neural network trained from scratch, and ImageNet "
  "pretrained MobileNetV3-Large and ResNet50. Duplicate images were removed from the D-Fire data set and each image "
  "was assigned to one of four classes: none, fire, smoke or both. The deep models were trained with two independent "
  "outputs and three random seeds. On the test set of 3824 images, MobileNetV3-Large and ResNet50 reached macro F1 "
  f"scores of {F1['mobilenetv3'].replace(',', '.')} and {F1['resnet50'].replace(',', '.')}. Performance dropped "
  "clearly on camera images from a source never used in training: the area under the curve for separating smoke "
  "frames from smoke free frames was 0.86 for ResNet50, 0.78 for MobileNetV3-Large and 0.50 for the baseline "
  "network. A test set drawn from the same source as the training data may therefore overstate field performance.",
  "Abstract", bold_prefix="Abstract—")
p("fire detection; smoke detection; deep learning; transfer learning; generalization.", "key words",
  bold_prefix="Keywords — ")

# ---------------- giriş ----------------
h1("Giriş")
p("Orman yangınları ilk dakikalarda küçük bir alanda başlar ve bu aşamada fark edilirse daha kolay kontrol altına "
  "alınır. Sabit kamera görüntülerinin otomatik izlenmesi bu amaçla bir uyarı katmanı sağlayabilir. Bu çalışmada "
  "problem, bir görüntünün dört sınıftan birine atanması olarak tanımlanmıştır: yok (alev de duman da yok), yangın "
  "(yalnız alev), duman (yalnız duman) ve ikisi (alev ve duman birlikte).")
p("Çalışma üç soruya yanıt aramaktadır: ön eğitimli derin ağlar klasik makine öğrenmesine ve sıfırdan eğitilen ağa "
  "göre ne kadar üstündür; hafif bir ağ büyük bir ağın başarımına yaklaşabilir mi; modeller eğitimde hiç "
  "görülmeyen bir kaynağa ne ölçüde geneller? Çalışmada alarm süresi, yani yangının ne kadar erken fark edildiği "
  "ölçülmemiştir.")

# ---------------- ilgili çalışmalar ----------------
h1("İlgili Çalışmalar")
p("Shamsoshoara vd. [@flame] insansız hava aracı görüntülerinden oluşan FLAME veri setini sunmuş; Xception ile ikili "
  "sınıflandırmada eğitim doğruluğu %96,79 iken farklı bir araçla çekilen testte %76,23 elde etmiştir. Joshi vd. "
  "[@joshi] aynı veride termal paletlerde %98–99'a ulaşmış, renkli görüntülerde en iyi tekli modelde %77'de, "
  "oylama yöntemiyle %91'de kalmıştır. D-Fire veri setini sunan çalışma [@venancio] düşük güçlü cihazlar için "
  "YOLOv4 tabanlı nesne tespiti yapmıştır. Mamadaliev vd. [@esfd] D-Fire üzerinde geliştirdikleri ESFD-YOLOv8n ile "
  "mAP@0,5 değerini %79,4 olarak bildirmiştir. Kumar vd. [@kumar] drone uygulamaları için hafif omurgalı "
  "segmentasyon modellerinin ResNet-50'ye yakın başarım verebildiğini göstermiştir. Toulouse vd. [@toulouse] piksel "
  "düzeyinde etiketli Corsican veri tabanını sunmuştur. Şafak ve Barışçı [@safak] mobil cihazlar için MobileNet "
  "tabanlı ikili sınıflandırmada %98,37 doğruluk bildirmiştir.")
table("lit_ozet", [["Çalışma", "Veri", "Görev"],
                   ["[@flame]", "FLAME", "Sınıflandırma, segmentasyon"],
                   ["[@joshi]", "FLAME", "İkili sınıflandırma"],
                   ["[@venancio]", "D-Fire", "Nesne tespiti"],
                   ["[@esfd]", "D-Fire", "Nesne tespiti"],
                   ["[@kumar]", "Corsican, FLAME, duman verileri", "Segmentasyon"],
                   ["[@toulouse]", "Corsican", "Piksel tespiti, veri seti"],
                   ["[@safak]", "Üç video/görüntü seti", "İkili sınıflandırma"]],
      "İncelenen çalışmalar", [1.2, 3, 2.8])
p("Bu çalışmaların çoğunda eğitimden bağımsız bir kaynakla sınama bulunmamaktadır. Dağılım dışı veride sinir "
  "ağlarının güven skorlarının davranışı için Hendrycks ve Gimpel [@ood] bir temel yöntem önermiştir; burada "
  "dağılım dışı örnek tespiti yapılmamış, yalnızca farklı bir kaynakta başarım ölçülmüştür.")

# ---------------- materyal ve yöntem ----------------
h1("Materyal ve Yöntem")
h2("Genel İş Akışı")
p("Ham veriden değerlendirmeye kadar uygulanan adımlar #F:akis#'de verilmiştir. Klasik modeller aynı bölmeyi "
  "kullanır, ancak elle tasarlanmış özelliklerle ve veri artırma olmadan eğitilir.")
figure("akis", FIG / "diyagram_akis.png", "Genel iş akışı", 15.5, wide=True)

h2("Veri Setleri")
p("Eğitim, doğrulama ve test için D-Fire [@dfire], [@venancio] kullanılmıştır: 21.527 görüntü, YOLO biçiminde yangın ve "
  "duman kutuları. Görüntü etiketi kutulardan türetilmiştir. Bağımsız test için AI For Mankind / HPWREN sürüm 1.0 "
  "(AFM) [@afm] kullanılmıştır: 744 görüntü, 640×480, her birinde bir duman kutusu. AFM dumansız görüntü "
  "içermediğinden HPWREN Fire Ignition Library (FIgLib) [@figlib] arşivinden 750 negatif kare alınmıştır: rastgele "
  "seçilen 150 renkli kamera dizisinin her birinden, dumanın ilk göründüğü andan en az 10 dakika önceki 5 kare. Bu "
  "karelerin dumansız olduğu arşivin zaman etiketine dayanır; tek tek doğrulanmamıştır. FLAME ve Corsican, duman "
  "etiketi taşımadıkları için kapsam dışı bırakılmıştır.")
table("veri", [["Bölme", "yok", "yangın", "duman", "ikisi", "Toplam"],
               ["Eğitim", "4.420", "594", "2.947", "2.914", "10.875"],
               ["Doğrulama", "780", "105", "520", "515", "1.920"],
               ["Test", "1.699", "200", "1.059", "866", "3.824"]],
      "D-Fire bölmelerinde sınıf sayıları", [1.8, 1, 1, 1, 1, 1.2])

h2("Veri Analizi")
p("Eleme sonrasında en büyük sınıf (yok, 6.899) en küçük sınıfın (yalnız yangın, 899) 7,67 katıdır; yalnız yangın "
  "görüntüleri toplamın %5,4'üdür. İki ikili soru olarak bakıldığında dengesizlik yangın için 2,2:1, duman için "
  "1,1:1'e inmektedir. Eksik etiket dosyası yoktur; 6.899 boş etiket dosyası negatif örnektir. 1.500 görüntülük "
  "örneklemde genişlik 162–3.456, yükseklik 142–2.304 piksel arasında değişmekte, 3 görüntü RGBA biçimindedir. "
  "#F:ornek#'de örnek görüntüler verilmiştir.")
figure("ornek", EDA / "samples_dfire.png", "D-Fire'dan sınıf başına dört rastgele örnek", 14, wide=True)
p("D-Fire'da toplam 23.799 kutu vardır (13.760 yangın, 10.039 duman). Yangın kutularının medyan alanı görüntünün "
  "%0,55'idir ve %63'ü %1'den küçüktür; duman kutularının medyan alanı %19,79'dur (#F:kutu#). AFM'de duman "
  "kutularının medyan alanı yalnızca %1,65'tir. Ortalama parlaklık D-Fire'da 0,371, AFM'de 0,463'tür "
  "(#F:kaynak#); iki kaynak arasında belirgin bir alan farkı vardır. Rastgele örneklerde etiket gürültüsü de "
  "gözlenmiştir (ör. belirgin alev içeren bir görüntünün yalnız “duman” etiketli olması).")
figure("kutu", EDA / "dfire_box_stats.png", "D-Fire kutu alanı dağılımı ve görüntü başına kutu sayısı")
figure("kaynak", EDA / "source_comparison.png", "D-Fire ve AFM'de parlaklık ve kanal ortalamaları")

h2("Ön İşleme ve Veri Sızıntısının Önlenmesi")
p("Algısal özeti (perceptual hash) aynı olan görüntülerden yalnızca biri tutulmuş, 21.527 görüntüden 16.619'u "
  "kalmıştır; dosyaların bayt düzeyinde aynı olduğu ayrıca doğrulanmamıştır. Aynı özet hem eğitimde hem testte "
  "varsa test kopyası korunmuştur. Eleme test içindeki yinelemeleri de kapsadığından test 4.306'dan 3.824'e "
  "inmiştir; bu nedenle sonuçlar orijinal D-Fire testiyle birebir karşılaştırılamaz. D-Fire'ın train/test ayrımı "
  "korunmuş, eğitimden sınıf oranları gözetilerek %15 doğrulama ayrılmıştır (tohum 42).")
p("Görüntüler RGB'ye çevrilip en-boy oranı korunmadan 224×224 piksele boyutlandırılmış, [0, 1] aralığına "
  "ölçeklenmiş ve ImageNet ortalama ve standart sapmasıyla standartlaştırılmıştır. Veri artırma yalnızca eğitim "
  "kümesine uygulanmıştır: yatay çevirme, ±10° döndürme, %5'e kadar öteleme, %90–110 ölçekleme ve parlaklık, "
  "kontrast, doygunluk, ton değişimi. Eşik ve epoch seçimi yalnızca doğrulama kümesinde yapılmıştır.")
p("Sızıntı tümüyle önlenememiştir: test görüntülerinin 1.447'sinin (%38) eğitim veya doğrulamada özet Hamming "
  "uzaklığı 4 ve altında olan bir benzeri vardır (8 ve altında: 1.834). Veride sahne kimliği olmadığından sahne "
  "düzeyinde bölme yapılamamış; bunun etkisi ayrı bir “temiz test” analiziyle ölçülmüştür.")

h2("Modeller ve Mimariler")
p("Seçilen beş modelin yapısı #F:mimari#'te, özellikleri #T:arch#'te verilmiştir.")
p("Her görüntü 128×128'e küçültülür; HSV renk histogramı (16, 8, 8 kutu), kanal ortalama ve standart sapmaları ile "
  "yerel ikili örüntü (LBP) histogramından 48 boyutlu bir vektör çıkarılır. Destek vektör makinesi (SVM) radyal "
  "tabanlı çekirdekle (C = 10, γ = scale, dengeli sınıf ağırlığı) sınıflar arasında doğrusal olmayan bir sınır "
  "öğrenir. Rastgele orman (RF) 300 karar ağacının oylamasıyla karar verir (dengeli sınıf ağırlığı). Bunlar derin "
  "olmayan referans olarak seçilmiştir.", bold_prefix="SVM ve rastgele orman: ")
p("Dört blokta ikişer 3×3 evrişim, toplu normalizasyon, ReLU ve 2×2 en büyük havuzlama bulunur. Evrişim yerel "
  "örüntüleri çıkarır, havuzlama çözünürlüğü yarıya indirir; global ortalama havuzlama sonrası %30 dropout ve "
  "doğrusal katman gelir. Transfer öğrenmenin katkısını görmek için sıfırdan eğitilmiştir.",
  bold_prefix="Temel CNN: ")
p("50 katmanlı ağda darboğaz bloklarının girdisi kısayol bağlantısıyla çıktısına eklenir; bu, derin ağların "
  "eğitimini kolaylaştırır [@resnet]. Güçlü bir transfer öğrenme referansı olarak seçilmiştir.",
  bold_prefix="ResNet50: ")
p("Ters artık bloklar, derinlik bazlı ayrılabilir evrişimler, sıkıştırma-uyarma (SE) modülleri ve h-swish "
  "etkinleştirmesi kullanır [@mnv3]. Kısıtlı cihazlara aday hafif ağ olarak seçilmiştir.",
  bold_prefix="MobileNetV3-Large: ")
p("Derin modellerin çıkışı iki nöronludur ve her biri ayrı bir sigmoid ile olasılığa çevrilir: yangın var/yok ve "
  "duman var/yok. Dört sınıf bu iki karardan türetilir: sınıf = yangın + 2 × duman. Softmax yerine bu yapının "
  "seçilmesinin nedeni, alev ve dumanın birlikte bulunabilmesi ve ikili hedeflerde dengesizliğin daha düşük "
  "olmasıdır. İki ön eğitimli ağda ImageNet ağırlıkları yüklenip son katman değiştirilmiş ve tüm katmanlar "
  "eğitilmiştir.")
figure("mimari", FIG / "diyagram_mimari.png", "Model mimarileri", 16.5, wide=True)
table("arch", [["Model", "Girdi", "Çıktı", "Başlangıç", "Parametre"],
               ["SVM-RBF", "48 özellik", "4 sınıf", "—", "—"],
               ["Rastgele orman", "48 özellik", "4 sınıf", "—", "300 ağaç"],
               ["Temel CNN", "224×224×3", "2 sigmoid", "Rastgele", "1,2 M"],
               ["MobileNetV3-L", "224×224×3", "2 sigmoid", "ImageNet", "4,2 M"],
               ["ResNet50", "224×224×3", "2 sigmoid", "ImageNet", "23,5 M"]],
      "Modellerin giriş ve çıkış yapısı", [2.1, 1.6, 1.4, 1.4, 1.7])

h2("Deney Düzeneği ve Eğitim Parametreleri")
p("Kod Python ile yazılmış; PyTorch, torchvision, scikit-learn, scikit-image, NumPy, Pillow ve imagehash "
  "kütüphaneleri kullanılmıştır. Derin modeller Google Colab'de NVIDIA T4 GPU üzerinde karma hassasiyetle "
  "eğitilmiştir. Üç derin model aynı bölme, aynı veri artırma ve #T:param#'teki aynı ayarlarla eğitilmiştir.")
table("param", [["Parametre", "Değer"],
                ["Epoch", "20 (erken durdurma yok)"],
                ["Yığın boyutu", "64"],
                ["Optimizasyon", "AdamW, ağırlık sönümü 10⁻⁴"],
                ["Öğrenme hızı", "3×10⁻⁴, kosinüs çizelgesi"],
                ["Kayıp", "Pozitif ağırlıklı ikili çapraz entropi"],
                ["Model seçimi", "En yüksek doğrulama makro-F1'li epoch"],
                ["Eşik seçimi", "Doğrulamada çıktı başına en yüksek F1"],
                ["Tohum / tekrar", "0, 1, 2 (klasik modeller: 42, tek koşu)"]],
      "Eğitim parametreleri", [1, 2])
p("Kayıp, her çıktı için ayrı hesaplanan ikili çapraz entropinin ortalamasıdır; az görülen pozitif sınıfın "
  "hatası, eğitimdeki negatif/pozitif oranına eşit bir w ağırlığıyla büyütülür:")
equation("L = −[ w · y · log σ(z) + (1 − y) · log(1 − σ(z)) ]        (1)")
p("Burada y hedef, z ağın ham çıktısı ve σ sigmoid fonksiyonudur. Hiperparametre araması ve çapraz doğrulama "
  "yapılmamıştır.")

h2("Değerlendirme Ölçütleri")
p("Doğru pozitif (DP), yanlış pozitif (YP) ve yanlış negatif (YN) sayılarıyla:")
equation("Kesinlik = DP/(DP+YP),  Duyarlılık = DP/(DP+YN)    (2)")
equation("F1 = 2 · Kesinlik · Duyarlılık / (Kesinlik + Duyarlılık)        (3)")
p("Tüm ölçütlerde yüksek değer daha iyidir; yanlış alarm oranında (dumansız karelerde alarm oranı) düşük değer "
  "iyidir. Ana ölçüt, dört sınıfın F1 değerlerinin ortalaması olan makro-F1'dir; küçük sınıfı büyüklerle eşit "
  "ağırlıkta saydığı için seçilmiştir. Doğruluk yardımcı ölçüttür. Sınıf başına duyarlılık kaçırılan yangınları, "
  "kesinlik yanlış alarm maliyetini gösterir. ROC eğrisi altındaki alan (AUC) eşikten bağımsız ayırma gücünü "
  "ölçer; 0,5 rastgele tahmine karşılık gelir. Hız için parametre sayısı ve tek görüntülük yığınla ölçülen "
  "çıkarım süresi verilmiştir. Model ve eşik seçimi doğrulama kümesinde, raporlanan değerler D-Fire testinde ve "
  "bağımsız kümelerde ölçülmüştür. Model kararları Grad-CAM [@gradcam] ile incelenmiştir. ± değerleri üç tohumun "
  "standart sapmasıdır.")

# ---------------- bulgular ----------------
h1("Bulgular")
h2("D-Fire Testinde Genel Karşılaştırma")
p("Aksi belirtilmedikçe derin model sonuçları doğrulama eşikleriyle verilmiştir. Ön eğitimli iki ağ diğer "
  "yöntemlerden belirgin biçimde üstündür ve birbirine çok yakındır (#T:main#). Sıfırdan eğitilen temel CNN "
  "makro-F1'de rastgele ormanın gerisinde kalmıştır. Temel CNN'in eğitim kaybı ve doğrulama makro-F1'i 20. "
  "epoch'ta hâlâ iyileşmekteydi (#F:egitim#); daha uzun eğitimin etkisi sınanmamıştır.")
table("main", T_MAIN, "D-Fire test sonuçları (n = 3.824)", [2.2, 2, 2, 1.4, 1.4], wide=True)
figure("egitim", FIG / "training_curves.png", "Eğitim kaybı ve doğrulama makro-F1 eğrileri", 15, wide=True)

h2("Sınıf Bazında Sonuçlar")
p("En zor sınıf yalnız yangındır (testte 200 örnek). Güçlü modellerde bu görüntülerin yaklaşık %20'si “ikisi” "
  "sınıfına atanmıştır: alev yakalanmakta, ancak ayrıca duman da bildirilmektedir (#F:cm#). Bu sınıfta SVM'in "
  "duyarlılığı (0,780) derin modellerden yüksektir; fakat SVM diğer sınıflarda çok daha fazla hata yapmaktadır "
  "(#T:class#). “Görüntüde yangın var mı?” sorusunda güçlü modellerin duyarlılığı yaklaşık 0,95'tir; bu, yalnız "
  "yangın sınıfının duyarlılığından farklı bir ölçüdür (#T:bin#).")
table("class", T_CLASS, "Dört sınıfın duyarlılıkları", [2.2, 2, 2, 2, 2], wide=True)
figure("cm", FIG / "confusion_matrices.png", "Karışıklık matrisleri (üç tohumun ortalaması)", wide=True)
table("bin", T_BIN, "Yangın ve duman çıktılarının ikili ölçütleri", [2.2, 1.2, 2, 2, 2, 2], wide=True)
figure("roc", FIG / "roc_pr_curves.png", "ROC ve kesinlik–duyarlılık eğrileri (tohum 0)", 13, wide=True)

h2("Eşik Seçimi ve Benzer Karelerin Etkisi")
p("D-Fire testinde eşik seçimi güçlü modellerin makro-F1'ini neredeyse değiştirmemiş, temel CNN'inkini düşürmüştür "
  "(#T:thr#). Eşikler ikili F1'e göre seçildiğinden dört sınıflı makro-F1'in artması beklenmek zorunda değildir. "
  "Eğitim veya doğrulamada benzeri olan test görüntüleri çıkarıldığında (modeller yeniden eğitilmeden) güçlü "
  "modellerde doğruluk yaklaşık 0,5–1,5, makro-F1 yaklaşık 2–3 puan düşmüştür (#T:clean#). Alt kümelerin sınıf "
  "dağılımı farklı olabileceğinden farkın tamamı sızıntıya bağlanamaz.")
table("thr", T_THR, "Sabit ve doğrulama eşikleriyle makro-F1", [1.6, 2, 2])
table("clean", T_CLEAN, "Benzer kareler çıkarıldığında sonuçlar", [2, 2.6, 1, 2, 2], wide=True)

h2("Bağımsız Veride Genelleme")
p("Tüm modellerde duman duyarlılığı AFM'de düşmüştür (#T:afm#). İki güçlü ağın D-Fire'daki yakınlığı burada aynı "
  "açıklıkta değildir: 0,5 eşiğinde ResNet50 (0,762 ± 0,077) MobileNetV3'ten (0,617 ± 0,041) belirgin biçimde "
  "yüksektir; doğrulama eşiğinde ortalamalar yaklaşır. Bu yakınlık MobileNetV3'te iki tohumda çok düşük seçilen "
  "duman eşiklerine (0,15 ve 0,10) dayanır (#T:seed#). AFM'de yangın alarmı neredeyse sıfırdır.")
table("afm", T_AFM, "AFM üzerinde duman duyarlılığı (n = 744)", [2, 2, 2, 2, 1.6], wide=True)
table("seed", T_AFM_SEED, "AFM duman duyarlılığı, tohum bazında", [1.9, 1.2, 1.1, 1.1, 1.5])
p("Dumansız FIgLib kareleri negatif olarak eklendiğinde ResNet50 AUC'de öndedir (#T:neg#). MobileNetV3'te "
  "doğrulama eşiği duyarlılığı yükseltirken yanlış alarmı yaklaşık %21'den %39'a çıkarmıştır. Temel CNN'in AUC "
  "değeri 0,50'dir: bu veride dumanlı ve dumansız kareleri ayıramamaktadır, dolayısıyla AFM'deki duyarlılığı tek "
  "başına bir başarı göstergesi değildir. Kesinlik 744 pozitif ve 750 negatif oranına aittir; sahada dumanlı "
  "kareler çok daha seyrek olacağından kesinlik çok daha düşük olur. Negatiflerin yaklaşık %10'u gece karesidir "
  "(AFM'de gece yoktur); bunlar çıkarıldığında AUC az değişmiştir. İki küme farklı dizilerden, yıllardan ve "
  "çözünürlüklerden geldiği için AUC bu farklardan da etkilenebilir.")
table("neg", T_NEG, "Dumansız karelerle duman ölçütleri (744 pozitif, 750 negatif)",
      [1.9, 1.1, 1.4, 1.4, 1.3, 1.5, 1.4], wide=True)

h2("Başarılı ve Başarısız Örnekler")
p("#F:gradcam#'da Grad-CAM haritaları verilmiştir. Gösterilen doğru tahminlerde odak çoğunlukla alev veya duman "
  "bölgesindedir. Yanlış alarmlardan biri süs ışıklarının yangın sanılmasıdır; “yanlış alarm” görünen bazı "
  "örneklerde alev veya duman gözle seçilebilmektedir ve bu etiket gürültüsüne işaret eder. Kaçırılanlar arasında "
  "uzak ya da gökyüzüyle karışan duman sütunları ve alaca karanlık sahneleri vardır. Her harita kendi en büyük "
  "değerine göre ölçeklendiğinden olasılık sıfıra yakın olsa bile kırmızı bölge görünür. Örnekler en emin doğru ve "
  "yanlış tahminlerden bilerek seçilmiştir; nicel bir sonuç değildir.")
figure("gradcam", FIG / "gradcam_mobilenetv3_seed0.png",
       "MobileNetV3 (tohum 0): doğru tahminler, yanlış alarmlar ve kaçırmalar", 11.5, wide=True)

# ---------------- literatür karşılaştırması ----------------
h1("Literatür ile Karşılaştırma")
p("#T:lit# bir sıralama değildir. İncelenen çalışmalar içinde D-Fire'ı bu çalışmadaki gibi dört sınıflı görüntü "
  "sınıflandırma için kullanan bir örnek bulunmamaktadır; D-Fire çalışmaları nesne tespiti yapmaktadır. mAP, kutu "
  "konumlarının da doğru olmasını gerektirdiğinden makro-F1 ile karşılaştırılamaz. Ayrıca bölme yöntemleri "
  "farklıdır: [@esfd] tüm veriyi rastgele %70/20/10 bölmüş ve yinelenen eleme bildirmemiştir.")
L = [["Çalışma / yıl", "Veri seti", "Yöntem", "Bildirilen sonuç", "Değerlendirme koşulu"],
     ["Mamadaliev vd. [@esfd], 2024", "D-Fire", "ESFD-YOLOv8n (tespit)", "P %80,1; R %72,7; mAP@0,5 %79,4",
      "Rastgele %70/20/10"],
     ["Shamsoshoara vd. [@flame], 2021", "FLAME", "Xception", "Test doğruluğu %76,23", "Farklı drone"],
     ["Joshi vd. [@joshi], 2024", "FLAME (RGB)", "VGG16; oylama", "Doğruluk %77; %91", "Farklı drone"],
     ["Kumar vd. [@kumar], 2024", "Duman verileri", "MobileNetV3-DeepLabv3+", "Duman IoU 0,759",
      "Aynı kaynaktan test"],
     ["Şafak ve Barışçı [@safak], 2023", "Üç veri seti", "Revize MobileNet", "Doğruluk %98,37; F1 %97,15",
      "Rastgele %80/20"]]
for m in ("mobilenetv3", "resnet50"):
    L.append(["Bu çalışma", "D-Fire", NAMES[m],
              f"Doğruluk {mean(m, lambda t: t['acc'])}; makro-F1 {F1[m]}; duman P {mean(m, lambda t: t['smoke']['precision'])}, "
              f"R {mean(m, lambda t: t['smoke']['recall'])}", "Yinelenen elenmiş D-Fire testi"])
table("lit", L, "Literatür ile karşılaştırma (görev ve protokoller farklıdır)", [2.4, 1.5, 2, 3, 2], wide=True)
p("Ortak gözlem, farklı kamera veya kaynaktan gelen testte başarımın düşebildiğidir: FLAME'de farklı araçla çekilen "
  "test [@flame], [@joshi] ve buradaki AFM sonucu bu yöndedir. Aynı kaynaktan ayrılan testlerde bildirilen yüksek "
  "değerler [@safak] bu nedenle saha başarımı olarak okunmamalıdır.")

# ---------------- tartışma ve sonuç ----------------
h1("Tartışma ve Sonuç")
p("D-Fire testinde en başarılı modeller ResNet50 ve MobileNetV3-Large (makro-F1 yaklaşık 0,89), en başarısız model "
  "dört sınıflı makro-F1'de temel CNN, ardından SVM'dir. Ön eğitimli ağlarla diğerleri arasındaki fark transfer "
  "öğrenmenin bu veri boyutunda önemli olduğunu düşündürmektedir; ancak temel CNN'in mimarisi de farklı olduğundan "
  "farkın tamamı ön eğitime atfedilemez. Bağımsız veride ResNet50 öndedir. MobileNetV3-Large yaklaşık 5,6 kat daha "
  "az parametreyle D-Fire'da benzer sonuç verdiği için hafif bir adaydır; süreler yalnızca T4 GPU'da ölçülmüş, uç "
  "cihazda sınanmamıştır.")
p("Bağımsız testteki düşüşün olası nedenleri AFM'deki uzak ve küçük duman, iki kaynak arasındaki parlaklık ve "
  "kamera açısı farkı ve 224×224 boyutlandırmada ayrıntı kaybıdır; bunlar ayrı deneylerle sınanmamıştır.")
p(f"MobileNetV3-Large, D-Fire testinde alevsiz ve dumansız görüntülerin yaklaşık %{tr(FA_MNV3, 1)}'sında alarm "
  "vermiştir; dumansız HPWREN karelerinde oran çok daha yüksektir. Bu haliyle modeller insan denetimi olmadan "
  "alarm sistemi olarak kullanılamaz.")
p("Çalışmanın amacına kısmen ulaşılmıştır: beş model aynı koşullarda karşılaştırılmış ve D-Fire'da yüksek başarım "
  "elde edilmiş, ancak görülmeyen kaynağa genelleme sahada kullanım için yeterli çıkmamıştır. FLAME görüntülerinin "
  "eğitime eklenmesi, yangın var/yok duyarlılığı yaklaşık 0,95 olduğu için yapılmamıştır; yalnız yangın sınıfının "
  "duyarlılığı ise 0,72–0,75'te kalmıştır. Faz 1'de planlanan 320–384 piksel deneyi de yapılmamıştır.")
p("Sınırlılıklar şunlardır:")
bullets(["yalnız yangın sınıfı küçüktür (testte 200 görüntü);",
         "benzer kareler bölmeler arasında kalmıştır ve doğrulama kümesi de bundan etkilenmiş olabilir;",
         "etiketlerde gürültü gözlenmiştir;",
         "bağımsız test yalnızca duman çıktısını ölçebilmektedir; negatifler ayrı bir arşivden seçilmiştir;",
         "D-Fire'ın kaynakları arasında HPWREN de vardır; eğitim verisiyle benzerlik taraması yapılmamıştır;",
         "yalnızca 224×224 giriş, üç tohum ve tek hiperparametre ayarı denenmiştir."])
p("Gelecek çalışmalar için daha yüksek giriş çözünürlüğü, farklı kaynaklardan eğitim verisi, hedef kameralardan "
  "dumansız örnekler, bulut ve sis gibi zor negatifler ve nesne tespiti yaklaşımı önerilir.")

p("Bilgilendirme", "Heading 5")
p("Kodlar: https://github.com/NursimaErkoc/yangin_tespit. Bu çalışma Uygulamalı Yapay Zekâ dersi"
  f"{HOCA} dönem projesidir. Data courtesy of HPWREN, University of California San Diego "
  "(https://www.hpwren.ucsd.edu/), CC BY-NC 4.0. HPWREN data are not intended to be used as a decision-making tool, "
  "or as a replacement for such tools.")
p("Kaynaklar", "Heading 5")
for key in cited:
    p(REFS[key], "Reference")

assert made_t == TABLES and made_f == FIGS
doc.core_properties.author = doc.core_properties.last_modified_by = KISI["ad"] if KISI else ""
doc.save(DEST / "Faz2_Raporu.docx")
print("tamam:", len(made_t), "tablo,", len(made_f), "şekil,", len(cited), "kaynak")
