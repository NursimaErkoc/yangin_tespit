"""Grad-CAM: modelin yangın/duman kararında görüntünün neresine baktığı.

Test setinden, kaydedilmiş logit'lere göre dört grup örnek seçilir:
  doğru yangın, doğru duman, en emin yanlış alarm (gerçek 'yok'), en emin kaçırma (gerçek yangın/duman).

    python -m src.gradcam --model mobilenetv3 --seed 0
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.infer import load_trained, to_tensor
from src.train import CLASSES, to_class, to_multilabel

TARGET_NAMES = ["yangın", "duman"]


def target_layer(model, name):
    return {"cnn": lambda: model.features[3], "resnet50": lambda: model.layer4,
            "mobilenetv3": lambda: model.features[-1]}[name]()


def grad_cam(model, layer, x, k):
    """x: (1,3,H,W); k: 0=yangın, 1=duman. [0,1] aralığında HxW ısı haritası döndürür."""
    store = {}

    def fwd(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    h = layer.register_forward_hook(fwd)
    model.zero_grad()
    logit = model(x)[0, k]
    logit.backward()
    h.remove()
    w = store["grad"].mean((2, 3), keepdim=True)
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy(), torch.sigmoid(logit).item()


def pick(prob, y, thr, n):
    tgt = to_multilabel(y).numpy()
    pred = np.stack([prob[:, 0] >= thr[0], prob[:, 1] >= thr[1]], 1)
    groups = []
    for k in range(2):
        ok = np.where((tgt[:, k] == 1) & pred[:, k])[0]
        groups.append((f"doğru {TARGET_NAMES[k]}", k, ok[np.argsort(-prob[ok, k])][:n]))
    for k in range(2):
        fa = np.where((tgt[:, k] == 0) & pred[:, k])[0]
        groups.append((f"yanlış alarm ({TARGET_NAMES[k]})", k, fa[np.argsort(-prob[fa, k])][:n]))
    for k in range(2):
        miss = np.where((tgt[:, k] == 1) & ~pred[:, k])[0]
        groups.append((f"kaçırma ({TARGET_NAMES[k]})", k, miss[np.argsort(prob[miss, k])][:n]))
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cnn", "resnet50", "mobilenetv3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="data/cache224")
    ap.add_argument("--n", type=int, default=4, help="grup başına örnek")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, thr = load_trained(args.model, args.seed, device)
    layer = target_layer(model, args.model)
    d = torch.load(Path("results") / f"{args.model}_seed{args.seed}_test_logits.pt")
    prob, y = torch.sigmoid(d["logits"]).numpy(), d["y"].numpy()
    xs = np.load(Path(args.cache) / "test_x.npy", mmap_mode="r")
    groups = pick(prob, y, thr, args.n)
    pred_cls = to_class(prob[:, 0] >= thr[0], prob[:, 1] >= thr[1])

    fig, axes = plt.subplots(len(groups), args.n, figsize=(2.6 * args.n, 2.9 * len(groups)), squeeze=False)
    for row, (title, k, idx) in enumerate(groups):
        for col in range(args.n):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(idx):
                continue
            i = idx[col]
            img = np.array(xs[i])
            cam, p = grad_cam(model, layer, to_tensor(img).unsqueeze(0).to(device), k)
            ax.imshow(img)
            ax.imshow(cam, cmap="jet", alpha=0.4)
            ax.set_title(f"{title}\ngerçek={CLASSES[y[i]]} tahmin={CLASSES[pred_cls[i]]}\n"
                         f"p({TARGET_NAMES[k]})={p:.2f}", fontsize=7)
    fig.suptitle(f"Grad-CAM — {args.model} seed {args.seed} (eşikler: yangın {thr[0]:.2f}, duman {thr[1]:.2f})")
    fig.tight_layout()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out = Path(args.out) / f"gradcam_{args.model}_seed{args.seed}.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
