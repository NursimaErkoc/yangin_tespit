"""Eğitilmiş modeli ve doğrulamada seçilen eşikleri yükleme, tek görüntü ön işleme."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from src.models import build_model
from src.train import MEAN, STD

NORM = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])


def load_trained(model_name, seed, device, ckpt_dir="checkpoints", results_dir="results"):
    model = build_model(model_name, pretrained=False)
    state = torch.load(Path(ckpt_dir) / f"{model_name}_seed{seed}_best.pt", map_location=device)
    model.load_state_dict(state)
    res = json.loads(Path(results_dir, f"{model_name}_seed{seed}.json").read_text(encoding="utf-8"))
    return model.to(device).eval(), tuple(res["val_tuned_thresholds"])


def load_image(path, size=224):
    """Önbellekle aynı şekilde: RGB, bilinear yeniden boyutlandırma, uint8."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def to_tensor(img_uint8):
    return NORM(torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1))
