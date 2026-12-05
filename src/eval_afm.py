"""AI For Mankind (HPWREN) bağımsız genelleme testi.

AFM v1.0'daki 744 görüntünün hepsinde duman var, hiçbirinde alev etiketi yok. Bu yüzden ölçülebilen:
  * duman duyarlılığı  = dumanı yakalanan görüntü oranı
  * yangın yanlış alarm oranı = alev olmadığı hâlde "yangın var" denen görüntü oranı
AFM'de negatif olmadığından, --neg_dir ile verilen dumansız kareler (src.fetch_figlib_neg) eklenirse
ayrıca duman ROC-AUC, kesinlik ve yanlış alarm oranı hesaplanır. Kesinlik, pozitif/negatif oranına bağlıdır.
Görüntü başına olasılıklar results/afm_probs.csv dosyasına yazılır.

    python -m src.eval_afm --afm_dir data/AFM_v1/extracted/annotated_bounding_box_hpwren/images
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from src.infer import load_image, load_trained, to_tensor
from src.train import CLASSES, to_class

MODELS = ["cnn", "mobilenetv3", "resnet50"]


def read_dir(d):
    paths = sorted(p for p in Path(d).iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("._"))
    if not paths:
        raise SystemExit(f"{d} içinde görüntü yok")
    return paths, torch.stack([to_tensor(im) for im in Parallel(n_jobs=-1)(delayed(load_image)(p) for p in paths)])


def predict(model, x, device):
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(x[i:i + 64].to(device))).float().cpu()
                          for i in range(0, len(x), 64)]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afm_dir", default="data/AFM_v1/extracted/annotated_bounding_box_hpwren/images")
    ap.add_argument("--neg_dir", help="dumansız görüntü klasörü")
    ap.add_argument("--probs", default="results/afm_probs.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/afm_eval.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths, x = read_dir(args.afm_dir)
    print("AFM görüntü:", len(x))
    neg_paths, x_neg = read_dir(args.neg_dir) if args.neg_dir else ([], None)
    if neg_paths:
        print("Dumansız görüntü:", len(x_neg))
    rows = []

    out = {"n_images": len(x), "n_negatives": len(neg_paths), "runs": [], "summary": {}}
    for m in MODELS:
        per_seed = []
        for s in args.seeds:
            try:
                model, thr = load_trained(m, s, device)
            except FileNotFoundError:
                continue
            prob = predict(model, x, device)
            neg = predict(model, x_neg, device) if neg_paths else None
            for source, ps, pr in (("afm", paths, prob), ("neg", neg_paths, neg)):
                rows += [[m, s, source, p.name, f"{a:.6f}", f"{b:.6f}"] for p, (a, b) in zip(ps, pr if ps else [])]
            for name, t in (("0.5", (0.5, 0.5)), ("val", thr)):
                fire, smoke = prob[:, 0] >= t[0], prob[:, 1] >= t[1]
                cls = to_class(fire, smoke)
                r = {"model": m, "seed": s, "threshold": name, "thr": list(map(float, t)),
                     "smoke_recall": float(smoke.mean()), "fire_false_alarm": float(fire.mean()),
                     "smoke_prob_median": float(np.median(prob[:, 1])),
                     "pred_dist": {c: int((cls == i).sum()) for i, c in enumerate(CLASSES)}}
                if neg is not None:
                    tp, fp = int(smoke.sum()), int((neg[:, 1] >= t[1]).sum())
                    r["smoke_auc"] = float(roc_auc_score(np.r_[np.ones(len(prob)), np.zeros(len(neg))],
                                                         np.r_[prob[:, 1], neg[:, 1]]))
                    r["smoke_precision"] = tp / (tp + fp) if tp + fp else 0.0
                    r["smoke_false_alarm"] = fp / len(neg)
                    r["neg_fire_false_alarm"] = float((neg[:, 0] >= t[0]).mean())
                out["runs"].append(r)
                per_seed.append(r)
        for name in ("0.5", "val"):
            rs = [r for r in per_seed if r["threshold"] == name]
            if rs:
                out["summary"][f"{m}|{name}"] = {
                    k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))]
                    for k in ("smoke_recall", "fire_false_alarm", "smoke_auc", "smoke_precision",
                              "smoke_false_alarm", "neg_fire_false_alarm") if k in rs[0]} | {"seeds": len(rs)}
    for k, v in out["summary"].items():
        print(f"{k:22s} duman duyarlılığı {v['smoke_recall'][0]:.3f}±{v['smoke_recall'][1]:.3f}  "
              f"yangın yanlış alarm {v['fire_false_alarm'][0]:.3f}±{v['fire_false_alarm'][1]:.3f}  (n={v['seeds']})")
        if "smoke_auc" in v:
            print(f"{'':22s} AUC {v['smoke_auc'][0]:.3f}  kesinlik {v['smoke_precision'][0]:.3f}  "
                  f"duman yanlış alarm {v['smoke_false_alarm'][0]:.3f}")
    if not out["runs"]:
        raise SystemExit("checkpoints/ içinde model ağırlığı yok; sonuç dosyalarına dokunulmadı")
    with Path(args.probs).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "source", "file", "p_fire", "p_smoke"])
        w.writerows(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
