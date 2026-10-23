"""Track 3 submission: fine-tuned ViTPose+ (dense COCO expert), flip TTA, DARK."""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from t3_infer import predict_boxes  # noqa: E402
from vitpose import ViTPose  # noqa: E402

_MODEL = None
_DEVICE = None
_N = 0
_T0 = 0.0


def load_model() -> None:
    global _MODEL, _DEVICE, _T0
    if _MODEL is not None:
        return
    cfg = json.load(open(os.path.join(HERE, "assets", "config.json")))
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViTPose(cfg["arch"])
    sd = torch.load(os.path.join(HERE, "assets", "weights.pt"), map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    model.eval().to(_DEVICE)
    if _DEVICE.type == "cuda":
        model.half()
    torch.set_grad_enabled(False)
    _MODEL = model
    _T0 = time.time()
    print(f"[submission] {cfg['arch']} ready on {_DEVICE}", flush=True)


def predict_image(sample: dict[str, Any]) -> dict[str, Any]:
    global _N
    if _MODEL is None:
        load_model()
    boxes = sample["boxes"]
    if not boxes:
        return {"keypoints": [], "scores": []}
    image = np.asarray(Image.open(sample["image_path"]).convert("RGB"))
    out_k: list[Any] = [None] * len(boxes)
    out_s: list[float] = [0.0] * len(boxes)
    good = [i for i, b in enumerate(boxes) if float(b[2]) > 1 and float(b[3]) > 1]
    for i in range(len(boxes)):
        if i not in good:
            x, y, w, h = [float(v) for v in boxes[i]]
            out_k[i] = [[x + w / 2, y + h / 2, 1.0]] * 17
            out_s[i] = 0.001
    for s in range(0, len(good), 32):
        chunk = good[s:s + 32]
        kps, scores = predict_boxes(_MODEL, image, [boxes[i] for i in chunk], _DEVICE,
                                    flip=True, half=_DEVICE.type == "cuda")
        for j, i in enumerate(chunk):
            out_k[i], out_s[i] = kps[j], scores[j]
    _N += 1
    if _N % 2000 == 0:
        print(f"[submission] {_N} images, {time.time() - _T0:.0f}s", flush=True)
    return {"keypoints": out_k, "scores": out_s}
