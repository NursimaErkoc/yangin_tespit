"""Faz 2 sunumunu Faz 1 şablonuyla üretir (kılavuzdaki başlık sırası). Gerekli: python-pptx, numpy.

    python -X utf8 rapor/make_sunum.py
"""
import copy

from docx.oxml.ns import qn
from pptx import Presentation
from pptx.util import Emu, Pt as PPt

from ortak import *  # noqa: F401,F403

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
                          "Uygulamalı Yapay Zeka Dersi — Dönem Projesi, 2. Faz Sonuç Sunumu"]
      + ([f"{KISI['ad']} — {KISI['no']}"] if KISI else []))

def bul(title_, lines, size=18):
    s_ = slide(title_)
    text(s_, lines, 457200, 1200000, 8229600, 3600000, size)
    return s_


def pic(title_, name, note=None):
    s_ = slide(title_)
    picture(s_, FIG / name, 1100000, 3200000 if note else 3750000)
    if note:
        text(s_, [note], 457200, 4400000, 8229600, 450000, 14)
    return s_


def tab(title_, rows, widths, size=12, note=None, note_y=3500000):
    s_ = slide(title_)
    stable(s_, rows, 1150000, size, widths)
    if note:
        text(s_, note, 457200, note_y, 8229600, 4900000 - note_y, 15)
    return s_


bul("Problem ve sorular", ["Görüntüyü dört sınıfa ayırmak: yok, yangın, duman, ikisi",
    "1. Ön eğitimli ağlar klasik ML ve sıfırdan CNN'den ne kadar iyi?",
    "2. Hafif ağ büyük ağa yaklaşabilir mi?",
    "3. Modeller görmedikleri bir kaynağa geneller mi?"], 20)

# 1. Genel iş akışı
pic("Genel iş akışı (pipeline)", "diyagram_akis.png", "Veri artırma yalnız eğitimde; epoch ve eşik seçimi yalnız doğrulamada")
tab("Veri setleri", [["Veri", "Görüntü", "Kullanım"],
    ["D-Fire eğitim", "10.875", "Model eğitimi"], ["D-Fire doğrulama", "1.920", "Epoch ve eşik seçimi"],
    ["D-Fire test", "3.824", "Ana test"], ["AI For Mankind", "744 dumanlı", "Bağımsız test"],
    ["HPWREN FIgLib", "750 dumansız", "Yanlış alarm, AUC"]], [2, 1.5, 2], 14,
    ["Sınıf dengesizliği: yalnız yangın %5,4; yangın kutularının %63'ü görüntünün %1'inden küçük"])
bul("Ön işleme ve veri sızıntısı", [
    "YOLO kutularından 4 sınıflı görüntü etiketi",
    "Aynı algısal özetli görüntüler elendi: 21.527 → 16.619; çakışmada test kopyası kaldı",
    "RGB, 224×224, ImageNet normalizasyonu",
    "Artırma (yalnız eğitim): çevirme, ±10° döndürme, öteleme, ölçek, renk",
    "Kalan risk: testin %38'inin train/val'de benzeri var; sahne bazlı bölme yapılamadı"])

# 2. Yöntemler ve mimariler
pic("Model mimarileri", "diyagram_mimari.png")
tab("Neden bu modeller?", [["Model", "Çalışma ilkesi", "Seçilme nedeni"],
    ["SVM-RBF", "Çekirdekle doğrusal olmayan sınır", "Klasik referans"],
    ["Random Forest", "300 karar ağacının oylaması", "Güçlü klasik referans"],
    ["Temel CNN", "4 evrişim bloğu, sıfırdan", "Transfer öğrenmenin katkısı"],
    ["MobileNetV3-L", "Derinlik bazlı evrişim + SE", "Hafif aday (4,2 M)"],
    ["ResNet50", "Artık (kısayol) bağlantıları", "Güçlü referans (23,5 M)"]], [1.6, 2.8, 2.2], 13)
bul("Çıkış katmanı", [
    "Derin modellerde 2 nöron + ayrı sigmoid: yangın var mı? duman var mı?",
    "sınıf = yangın + 2 × duman  (yok, yangın, duman, ikisi)",
    "Neden softmax değil: alev ve duman birlikte olabilir; ikili hedeflerde dengesizlik daha az (2,2:1 ve 1,1:1)",
    "Klasik modeller: 48 boyutlu vektör → doğrudan 4 sınıf"])

# 3. Deneysel düzenek
tab("Deneysel düzenek ve eğitim parametreleri", [["Parametre", "Değer"],
    ["Ortam", "Python, PyTorch, scikit-learn; Colab NVIDIA T4"],
    ["Epoch / yığın", "20 / 64 (erken durdurma yok)"],
    ["Optimizasyon", "AdamW, lr 3×10⁻⁴, ağırlık sönümü 10⁻⁴"],
    ["Öğrenme hızı planı", "Kosinüs"],
    ["Model seçimi", "En yüksek doğrulama makro-F1"],
    ["Eşik seçimi", "Doğrulamada çıktı başına en yüksek F1"],
    ["Tekrar", "3 tohum (0, 1, 2); klasik modeller tek koşu"],
    ["Adil karşılaştırma", "Derin modellerde aynı bölme, artırma ve ayarlar"]], [1.5, 4], 13)
bul("Kayıp fonksiyonu", [
    "İkili çapraz entropi (her çıktı için ayrı), pozitif örnek ağırlıklı",
    "L = −[ w · y · log σ(z) + (1 − y) · log(1 − σ(z)) ]",
    "w = eğitimdeki negatif / pozitif oranı",
    "Gerekçe: iki bağımsız evet/hayır sorusu; az görülen pozitifin hatası daha ağır sayılır"])

# 4. Metrikler
tab("Performans metrikleri (yüksek = iyi)", [["Metrik", "Neyi ölçer", "Neden"],
    ["Makro-F1 (ana)", "4 sınıfın F1 ortalaması", "Küçük sınıf eşit ağırlıkta"],
    ["Doğruluk", "Doğru tahmin oranı", "Yardımcı ölçüt"],
    ["Duyarlılık", "Yakalanan gerçek vaka", "Kaçan yangın pahalı"],
    ["Kesinlik", "Doğru çıkan alarm", "Yanlış alarm maliyeti"],
    ["ROC-AUC", "Eşikten bağımsız ayırma", "0,5 = rastgele"],
    ["Parametre, ms/görüntü", "Boyut ve hız (düşük = iyi)", "Kısıtlı cihaz"]], [2, 2.4, 2.2], 13,
    ["Seçim doğrulamada; raporlanan değerler D-Fire testi ve bağımsız kümelerde"], 3650000)

# 5. Sonuçlar
tab("Ana sonuçlar (D-Fire test)", T_MAIN, [2, 2, 2, 1.4, 1.4], 13,
    ["D-Fire testinde MobileNetV3 ≈ ResNet50; yaklaşık 5,6 kat daha az parametre"], 3950000)
tab("Sınıf bazında duyarlılık", T_CLASS, [2, 2, 2, 2, 2], 12)
pic("En zor sınıf: yalnız yangın", "confusion_matrices.png",
    "“Yangın var mı?” duyarlılığı ~0,95; yalnız yangın sınıfı ~0,72–0,75")
pic("Eğitim süreci", "training_curves.png", "Temel CNN 20. epoch'ta hâlâ iyileşiyordu")
pic("ROC ve kesinlik–duyarlılık", "roc_pr_curves.png")
tab("Benzer karelerin etkisi", [T_CLEAN[0]] + [r for r in T_CLEAN[1:] if "> 8" not in r[1]], [2, 2.4, 1, 2, 2], 13,
    ["Güçlü modellerde makro-F1 ~2–3 puan düşüyor"], 3700000)
tab("Bağımsız test: başarı düşüyor", T_AFM, [2, 2, 2, 2, 1.6], 12,
    ["D-Fire ~0,96 → AFM (MNv3 / ResNet50): eşik 0,5'te 0,62 / 0,76; val eşiğinde 0,77 / 0,78"], 2900000)
tab("Dumansız karelerle test (HPWREN)", T_NEG, [2, 1.2, 1.5, 1.4, 1.3, 1.6, 1.5], 12,
    ["744 dumanlı + 750 tutuşma öncesi kare", "AUC: ResNet50 0,86 · MobileNetV3 0,78 · temel CNN 0,50 (rastgele)",
     "Veri: HPWREN, UC San Diego (CC BY-NC 4.0)"], 2900000)
s = slide("Başarılı ve başarısız örnekler (Grad-CAM)")
picture(s, FIG / "gradcam_mobilenetv3_seed0.png", 1050000, 3800000, 457200, 3600000)
text(s, ["Üst 2 satır: doğru yangın ve duman",
         "Orta 2 satır: yanlış alarmlar (ör. süs ışıkları; bazılarında etiket hatalı görünüyor)",
         "Alt 2 satır: kaçırmalar (uzak / gökyüzüyle karışan duman, alaca karanlık)",
         "Olasılık ≈ 0 olsa da harita kırmızı bölge gösterir"], 4450000, 1300000, 4200000, 3300000, 16)

# 6. Literatür
tab("Literatür ile karşılaştırma", [["Çalışma / yıl", "Veri", "Yöntem", "Sonuç"],
    ["Mamadaliev vd., 2024", "D-Fire", "ESFD-YOLOv8n (tespit)", "mAP@0,5 %79,4"],
    ["Shamsoshoara vd., 2021", "FLAME", "Xception", "Doğruluk %76,23"],
    ["Joshi vd., 2024", "FLAME RGB", "VGG16 + oylama", "Doğruluk %91"],
    ["Şafak ve Barışçı, 2023", "3 veri seti", "Revize MobileNet", "Doğruluk %98,37"],
    ["Bu çalışma", "D-Fire", "MobileNetV3-L", "Doğruluk %93,2; makro-F1 0,892"],
    ["Bu çalışma", "D-Fire", "ResNet50", "Doğruluk %93,3; makro-F1 0,893"]], [2.2, 1.4, 2, 2.4], 12,
    ["Görev, veri ve bölmeler farklı: doğrudan üstünlük çıkarılamaz",
     "D-Fire çalışmaları nesne tespiti yapıyor; mAP ile makro-F1 kıyaslanamaz"], 3600000)

# 7. Tartışma
bul("Tartışma ve genel değerlendirme", [
    "En başarılı: ResNet50 ≈ MobileNetV3 (D-Fire); bağımsız veride ResNet50 önde",
    "En başarısız: temel CNN (makro-F1 0,69; bağımsız veride AUC 0,50)",
    "Düşüşün olası nedenleri: uzak küçük duman, kamera/parlaklık farkı, 224 px (sınanmadı)",
    "Amaç kısmen sağlandı: D-Fire'da yüksek başarı, genelleme saha için yetersiz",
    "İnsan denetimi olmadan alarm sistemi olarak kullanılamaz"])
bul("Sınırlılıklar ve sonraki adımlar", [
    "Küçük yangın sınıfı, etiket gürültüsü, benzer kare sızıntısı",
    "Yalnız 224 px, 3 tohum, hiperparametre araması yok",
    "Uç cihaz hızı ve alarm süresi ölçülmedi",
    "Sonraki adım: yüksek çözünürlük, çok kaynaklı eğitim, bulut/sis negatifleri, nesne tespiti"])
cover(ref_prs.slides[12], ["Teşekkürler", "Kod ve raporlar: github.com/NursimaErkoc/yangin_tespit"])
prs.core_properties.author = prs.core_properties.last_modified_by = KISI["ad"] if KISI else ""
prs.save(DEST / "Faz2_Sunum.pptx")
print("tamam", len(prs.slides), "slayt")
