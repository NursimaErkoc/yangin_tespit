"""Rapor (make_bildiri.py) ve sunumun (make_sunum.py) ortak sayıları; results/ dosyalarından okunur."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, OUT = ROOT / "results", ROOT / "results" / "figures", ROOT / "rapor"
# Kişisel bilgiler depoya girmez: --teslim ile rapor/kisisel.json okunur ve çıktı teslim/ klasörüne yazılır.
TESLIM = "--teslim" in sys.argv
KISI = json.loads((OUT / "kisisel.json").read_text(encoding="utf-8")) if TESLIM else None
DEST = ROOT / "teslim" if TESLIM else OUT
DEST.mkdir(exist_ok=True)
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


