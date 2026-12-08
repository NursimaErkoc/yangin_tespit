"""İş akışı ve model mimarisi diyagramlarını results/figures/ altına çizer (src/ koduyla birebir).

    .venv\\Scripts\\python rapor/make_diyagram.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "results" / "figures"
BLUE, ORANGE, GREEN, GREY, PINK = "#dbe7f6", "#fde3c8", "#dcefd9", "#ececec", "#f6dbe6"


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color, size=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="#444444", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)


def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"))


def chain(ax, y, items, x0=0.1, w=1.25, gap=0.18, h=0.8, size=7.5):
    for i, (text, color) in enumerate(items):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, text, color, size)
        if i:
            arrow(ax, (x - gap, y + h / 2), (x, y + h / 2))


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def pipeline():
    fig, ax = canvas(7.3, 3.5)
    chain(ax, 2.55, [("Ham veri\nD-Fire\n21.527 görüntü", BLUE), ("Veri analizi\nsınıf, kutu,\nboyut, parlaklık", BLUE),
                     ("Etiket dönüşümü\nYOLO kutusu →\n4 sınıf", ORANGE), ("Yinelenen eleme\nalgısal özet\n→ 16.619", ORANGE),
                     ("Veri bölme\neğitim 10.875\ndoğr. 1.920\ntest 3.824", ORANGE)], x0=0.05, h=0.85)
    box(ax, 5.77, 1.35, 1.25, 0.85, "Ön işleme\nRGB, 224×224\nImageNet norm.", ORANGE, 7.5)
    arrow(ax, (6.4, 2.55), (6.4, 2.2))
    box(ax, 3.95, 1.35, 1.45, 0.85, "Veri artırma\n(YALNIZ eğitim)\nçevirme, döndürme,\nöteleme, ölçek, renk", PINK, 7.2)
    arrow(ax, (5.77, 1.77), (5.4, 1.77))
    box(ax, 2.0, 1.35, 1.6, 0.85, "Eğitim\nSVM, RF, CNN,\nMobileNetV3,\nResNet50", GREEN, 7.5)
    arrow(ax, (3.95, 1.77), (3.6, 1.77))
    box(ax, 0.05, 1.35, 1.6, 0.85, "Doğrulama\nepoch seçimi,\neşik seçimi", GREEN, 7.5)
    arrow(ax, (2.0, 1.77), (1.65, 1.77))
    box(ax, 0.05, 0.1, 1.6, 0.8, "Test\nD-Fire, 3.824\n+ temiz alt küme", BLUE, 7.5)
    arrow(ax, (0.85, 1.35), (0.85, 0.9))
    box(ax, 2.0, 0.1, 2.3, 0.8, "Bağımsız test\nAFM (744 dumanlı)\n+ HPWREN (750 dumansız)", BLUE, 7.5)
    arrow(ax, (1.65, 0.5), (2.0, 0.5))
    box(ax, 4.65, 0.1, 2.37, 0.8, "Değerlendirme\nmetrikler, karışıklık matrisi,\nROC/PR, Grad-CAM", GREY, 7.5)
    arrow(ax, (4.3, 0.5), (4.65, 0.5))
    save(fig, "diyagram_akis.png")


def architectures():
    fig, ax = canvas(7.3, 5.3)

    def title(y, text):
        ax.text(0.05, y, text, fontsize=8.5, fontweight="bold", va="bottom")

    title(5.07, "(a) Klasik ML (SVM-RBF, Random Forest)")
    chain(ax, 4.35, [("Görüntü\n128×128×3", GREY), ("HSV histogramı\n16+8+8 = 32", BLUE),
                     ("HSV ort. ve std\n6", BLUE), ("LBP (P=8, R=1)\nhistogramı 10", BLUE),
                     ("SVM veya RF\n48 boyutlu girdi\n→ 4 sınıf", GREEN)], h=0.65, w=1.28)
    title(3.97, "(b) Temel CNN (sıfırdan)")
    blocks = [(f"Blok {i}\n2× Conv 3×3\n{c} filtre\nBN, ReLU\nMaxPool 2×2\n→ {s}×{s}×{c}", BLUE)
              for i, (c, s) in enumerate(((32, 112), (64, 56), (128, 28), (256, 14)), 1)]
    chain(ax, 2.95, [("Girdi\n224×224×3", GREY)] + blocks + [("Global ort.\nhavuzlama\n256", ORANGE),
                     ("Dropout 0,3\nDoğrusal 256→2\nsigmoid", GREEN)], w=0.9, gap=0.13, h=0.95, size=5.8)
    title(2.57, "(c) ResNet50 (ImageNet ön eğitimli)")
    stages = [(f"Aşama {i}\n{n}× darboğaz\n1×1, 3×3, 1×1\n+ kısayol\n→ {s}×{s}×{c}", BLUE)
              for i, (n, c, s) in enumerate(((3, 256, 56), (4, 512, 28), (6, 1024, 14), (3, 2048, 7)), 1)]
    chain(ax, 1.55, [("Girdi 224\nConv 7×7, 64\nadım 2\nMaxPool\n→ 56×56×64", GREY)] + stages
          + [("Global ort.\nhavuzlama\n2048", ORANGE), ("Doğrusal\n2048→2\nsigmoid", GREEN)],
          w=0.9, gap=0.13, h=0.95, size=5.8)
    title(1.17, "(d) MobileNetV3-Large (ImageNet ön eğitimli)")
    chain(ax, 0.15, [("Girdi\n224×224×3", GREY), ("Conv 3×3, 16\nadım 2\nh-swish\n→ 112×112", BLUE),
                     ("15× ters artık blok\n1×1 genişlet →\nderinlik-bazlı\n3×3 / 5×5\n(SE) → 1×1 daralt\n→ 7×7×160", BLUE),
                     ("Conv 1×1, 960\n→ global ort.\nhavuzlama", ORANGE),
                     ("Doğrusal 960→1280\nh-swish\nDropout 0,2", ORANGE), ("Doğrusal\n1280→2\nsigmoid", GREEN)],
          w=1.05, gap=0.17, h=0.95, size=5.8)
    save(fig, "diyagram_mimari.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    architectures()
    print("tamam")
