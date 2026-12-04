"""AI For Mankind (HPWREN) bağımsız genelleme testi.

AFM v1.0'daki 744 görüntünün hepsinde duman var, hiçbirinde alev etiketi yok. Bu yüzden ölçülebilen:
  * duman duyarlılığı  = dumanı yakalanan görüntü oranı
  * yangın yanlış alarm oranı = alev olmadığı hâlde "yangın var" denen görüntü oranı
Negatif (dumansız) örnek olmadığından kesinlik/özgüllük hesaplanamaz (raporda sınırlılık).

    python -m src.eval_afm --afm_dir data/AFM_v1/extracted/annotated_bounding_box_hpwren/images
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

from src.infer import load_image, load_trained, to_tensor
from src.train import CLASSES, to_class

MODELS = ["cnn", "mobilenetv3", "resnet50"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afm_dir", default="data/AFM_v1/extracted/annotated_bounding_box_hpwren/images")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/afm_eval.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(p for p in Path(args.afm_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise SystemExit(f"{args.afm_dir} içinde görüntü yok")
    x = torch.stack([to_tensor(im) for im in Parallel(n_jobs=-1)(delayed(load_image)(p) for p in paths)])
    print("AFM görüntü:", len(x))

    out = {"n_images": len(x), "runs": [], "summary": {}}
    for m in MODELS:
        per_seed = []
        for s in args.seeds:
            try:
                model, thr = load_trained(m, s, device)
            except FileNotFoundError:
                continue
            with torch.no_grad():
                prob = torch.cat([torch.sigmoid(model(x[i:i + 64].to(device))).float().cpu()
                                  for i in range(0, len(x), 64)]).numpy()
            for name, t in (("0.5", (0.5, 0.5)), ("val", thr)):
                fire, smoke = prob[:, 0] >= t[0], prob[:, 1] >= t[1]
                cls = to_class(fire, smoke)
                r = {"model": m, "seed": s, "threshold": name, "thr": list(map(float, t)),
                     "smoke_recall": float(smoke.mean()), "fire_false_alarm": float(fire.mean()),
                     "smoke_prob_median": float(np.median(prob[:, 1])),
                     "pred_dist": {c: int((cls == i).sum()) for i, c in enumerate(CLASSES)}}
                out["runs"].append(r)
                per_seed.append(r)
        for name in ("0.5", "val"):
            rs = [r for r in per_seed if r["threshold"] == name]
            if rs:
                out["summary"][f"{m}|{name}"] = {
                    k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))]
                    for k in ("smoke_recall", "fire_false_alarm")} | {"seeds": len(rs)}
    for k, v in out["summary"].items():
        print(f"{k:22s} duman duyarlılığı {v['smoke_recall'][0]:.3f}±{v['smoke_recall'][1]:.3f}  "
              f"yangın yanlış alarm {v['fire_false_alarm'][0]:.3f}±{v['fire_false_alarm'][1]:.3f}  (n={v['seeds']})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
