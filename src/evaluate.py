"""Derin model sonuçlarını seed'ler üzerinden toplar, tabloları ve grafikleri üretir.

Girdi:  results/<model>_seed<k>.json ve results/<model>_seed<k>_test_logits.pt (train.py çıktısı),
        results/classical_full.json (klasik ML)
Çıktı:  results/summary.csv, results/summary.md, results/figures/*.png

    python -m src.evaluate
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from src.train import CLASSES, to_multilabel

MODELS = ["cnn", "mobilenetv3", "resnet50"]
NAMES = {"cnn": "Temel CNN", "mobilenetv3": "MobileNetV3-L", "resnet50": "ResNet50"}
TARGETS = ["yangın", "duman"]


def load_runs(res_dir: Path):
    runs = defaultdict(list)
    for f in sorted(res_dir.glob("*_seed*.json")):
        m = re.fullmatch(r"(\w+?)_seed(\d+)\.json", f.name)
        if m and m.group(1) in MODELS:
            runs[m.group(1)].append(json.loads(f.read_text(encoding="utf-8")))
    return runs


def row_of(r, key):
    t = r[key]
    return {"acc": t["acc"], "macro_f1": t["macro_f1"],
            **{f"rec_{c}": t["recall"][c] for c in CLASSES},
            "fire_recall": t["fire"]["recall"], "fire_prec": t["fire"]["precision"], "fire_auc": t["fire"]["auc"],
            "smoke_recall": t["smoke"]["recall"], "smoke_prec": t["smoke"]["precision"],
            "smoke_auc": t["smoke"]["auc"]}


def summarize(runs, res_dir: Path):
    rows = []
    for model in MODELS:
        if model not in runs:
            continue
        for key, label in (("test", "eşik 0.5"), ("test_tuned_thr", "doğrulama eşiği")):
            df = pd.DataFrame([row_of(r, key) for r in runs[model]])
            row = {"model": NAMES[model], "eşik": label, "seed": len(df),
                   "params_M": runs[model][0]["params"] / 1e6,
                   "ms_per_image": float(np.mean([r["ms_per_image"] for r in runs[model]]))}
            for c in df.columns:
                row[c] = df[c].mean()
                row[c + "_std"] = df[c].std(ddof=0)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(res_dir / "summary.csv", index=False)

    lines = ["| Model | Eşik | Doğruluk | Makro-F1 | Yangın duyarlılığı | Duman duyarlılığı | Param (M) | ms/görüntü |",
             "|---|---|---|---|---|---|---|---|"]
    cl = res_dir / "classical_full.json"
    if cl.exists():
        for r in json.loads(cl.read_text(encoding="utf-8"))["results"]:
            lines.append(f"| {r['model']} | — | {r['test_acc']:.3f} | {r['test_macro_f1']:.3f} | "
                         f"{r['test_per_class_recall']['yangin']:.2f} (yalnız yangın sınıfı) | — | — | — |")
    pm = lambda r, k: f"{r[k]:.3f} ± {r[k + '_std']:.3f}"
    for _, r in out.iterrows():
        lines.append(f"| {r['model']} | {r['eşik']} | {pm(r, 'acc')} | {pm(r, 'macro_f1')} | "
                     f"{pm(r, 'fire_recall')} | {pm(r, 'smoke_recall')} | {r['params_M']:.1f} | {r['ms_per_image']:.1f} |")
    (res_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


def plot_confusions(runs, fig_dir: Path):
    models = [m for m in MODELS if m in runs]
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.2))
    for ax, m in zip(np.atleast_1d(axes), models):
        cm = np.sum([np.array(r["test_tuned_thr"]["confusion"]) for r in runs[m]], 0) / len(runs[m])
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]:.0f})", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.set_title(f"{NAMES[m]} ({len(runs[m])} seed ort.)")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_curves(res_dir: Path, runs, fig_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for m in MODELS:
        f = res_dir / f"{m}_seed0_test_logits.pt"
        if m not in runs or not f.exists():
            continue
        d = torch.load(f)
        prob = torch.sigmoid(d["logits"]).numpy()
        tgt = to_multilabel(d["y"].numpy()).numpy()
        for k in range(2):
            fpr, tpr, _ = roc_curve(tgt[:, k], prob[:, k])
            axes[0, k].plot(fpr, tpr, label=f"{NAMES[m]} (AUC={auc(fpr, tpr):.3f})")
            p, r, _ = precision_recall_curve(tgt[:, k], prob[:, k])
            axes[1, k].plot(r, p, label=f"{NAMES[m]} (AP={auc(r, p):.3f})")
    for k, t in enumerate(TARGETS):
        axes[0, k].plot([0, 1], [0, 1], "k--", lw=0.8)
        axes[0, k].set(title=f"ROC — {t}", xlabel="Yanlış pozitif oranı", ylabel="Duyarlılık")
        axes[1, k].set(title=f"Kesinlik–Duyarlılık — {t}", xlabel="Duyarlılık", ylabel="Kesinlik")
        for ax in axes[:, k]:
            ax.legend(loc="lower right" if ax in axes[0] else "lower left", fontsize=8)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)


def plot_history(runs, fig_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in MODELS:
        for i, r in enumerate(runs.get(m, [])):
            h = pd.DataFrame(r["history"])
            kw = {"color": f"C{MODELS.index(m)}", "alpha": 0.8, "label": NAMES[m] if i == 0 else None}
            axes[0].plot(h.epoch, h.train_loss, **kw)
            axes[1].plot(h.epoch, h.val_macro_f1, **kw)
    axes[0].set(title="Eğitim kaybı", xlabel="Epoch")
    axes[1].set(title="Doğrulama makro-F1", xlabel="Epoch")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def clean_test(runs, res_dir: Path, splits_csv: Path, cutoffs=(4, 8)):
    """Sızıntı analizi: train/val'de neredeyse aynısı (phash Hamming <= k) olan test görüntüleri çıkarılınca
    metrikler ne kadar düşüyor? Yeniden eğitim gerektirmez; kaydedilmiş test logit'leri kullanılır.
    Test sırası = splits.csv'deki test satırlarının sırası (cache_images aynı sırayla yazar)."""
    from src.prepare_data import min_hamming
    from src.train import metrics

    df = pd.read_csv(splits_csv, dtype={"phash": str})
    te, tr = df[df.split == "test"], df[df.split != "test"]
    dist = min_hamming(te["phash"].tolist(), tr["phash"].tolist())
    y_csv = te["label"].to_numpy()
    subsets = [("tüm test", np.ones(len(te), bool))] + [(f"temiz (Hamming > {k})", dist > k) for k in cutoffs]

    rows = []
    for m in MODELS:
        for r in runs.get(m, []):
            f = res_dir / f"{m}_seed{r['seed']}_test_logits.pt"
            if not f.exists():
                continue
            d = torch.load(f)
            assert len(d["y"]) == len(te) and (d["y"].numpy() == y_csv).all(), \
                f"{f.name}: test sırası splits.csv ile uyuşmuyor"
            thr = tuple(r["val_tuned_thresholds"])
            for name, mask in subsets:
                tm = torch.from_numpy(mask)
                mt = metrics(d["logits"][tm], d["y"][tm], thr)
                rows.append({"model": NAMES[m], "seed": r["seed"], "alt küme": name, "n": int(mask.sum()),
                             "acc": mt["acc"], "macro_f1": mt["macro_f1"], "rec_yangin": mt["recall"]["yangin"],
                             "fire_recall": mt["fire"]["recall"], "smoke_recall": mt["smoke"]["recall"]})
    if not rows:
        return
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(res_dir / "clean_test_per_seed.csv", index=False)

    lines = ["Doğrulama eşikleriyle; seed ortalaması ± std. 'Temiz' = train/val'de phash Hamming uzaklığı ≤ k "
             "olan benzeri bulunmayan test görüntüleri.", "",
             "| Model | Test alt kümesi | n | Doğruluk | Makro-F1 | Yangın duyarlılığı | Duman duyarlılığı |",
             "|---|---|---|---|---|---|---|"]
    for name, _ in subsets:
        for m in MODELS:
            g = per_seed[(per_seed["model"] == NAMES.get(m)) & (per_seed["alt küme"] == name)]
            if g.empty:
                continue
            pm = lambda k: f"{g[k].mean():.3f} ± {g[k].std(ddof=0):.3f}"
            lines.append(f"| {NAMES[m]} | {name} | {g['n'].iloc[0]} | {pm('acc')} | {pm('macro_f1')} | "
                         f"{pm('fire_recall')} | {pm('smoke_recall')} |")
    counts = {f"<= {k}": int((dist <= k).sum()) for k in (2, 4, 6, 8, 10)}
    lines += ["", f"Test görüntülerinin train/val'e en yakın Hamming uzaklığı (n={len(te)}): {counts}"]
    (res_dir / "clean_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--splits", default="data/splits.csv")
    args = ap.parse_args()
    res_dir = Path(args.results)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(res_dir)
    if not runs:
        raise SystemExit("results/ altında <model>_seed<k>.json bulunamadı; önce src.train çalıştırın.")
    summarize(runs, res_dir)
    plot_confusions(runs, fig_dir)
    plot_curves(res_dir, runs, fig_dir)
    plot_history(runs, fig_dir)
    print("grafikler:", fig_dir)
    if Path(args.splits).exists():
        try:  # yan analiz: hata verirse ana çıktılar yine de üretilmiş olsun
            clean_test(runs, res_dir, Path(args.splits))
        except Exception as e:
            print("temiz test analizi başarısız:", repr(e))
    else:
        print(f"{args.splits} yok: temiz test analizi atlandı")


if __name__ == "__main__":
    main()
