"""Track 2 submission: calibrated attribute probabilities, L1/NLL distance mix."""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from par_infer import Predictor  # noqa: E402

_P: Predictor | None = None


def load_model() -> None:
    global _P
    if _P is None:
        _P = Predictor()


def rank_gallery(sample: dict[str, Any]) -> dict[str, Any]:
    load_model()
    cfg = _P.cfg
    logits = _P.logits([g["image_path"] for g in sample["gallery"]])
    if not cfg.get("t2_use_bias", True):
        logits = logits - _P.bias.numpy()
    p = 1.0 / (1.0 + np.exp(-np.clip(logits / cfg.get("t2_temp", 1.0), -30, 30)))
    p = np.clip(p, 1e-4, 1 - 1e-4).astype(np.float64)
    q = np.asarray(sample["queries"], dtype=np.float64)
    alpha = float(cfg.get("t2_alpha", 1.0))
    l1 = p.sum(1)[None, :] + q @ (1 - 2 * p).T
    lp, ln = np.log(p), np.log(1 - p)
    nll = -(q @ lp.T + (1 - q) @ ln.T)
    dist = alpha * l1 + (1 - alpha) * nll
    print(f"[submission] distances {dist.shape}", flush=True)
    return {"distances": dist.astype(np.float32)}
