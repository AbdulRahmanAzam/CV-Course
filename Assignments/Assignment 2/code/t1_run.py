"""Track 1 submission: CLIP ViT attribute model with calibrated per-attribute bias."""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from par_infer import Predictor  # noqa: E402

BATCH_SIZE = 1024
_P: Predictor | None = None


def load_model() -> None:
    global _P
    if _P is None:
        _P = Predictor()


def predict_batch(samples: list[dict[str, Any]]) -> list[list[float]]:
    load_model()
    logits = _P.logits([s["image_path"] for s in samples])
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    probs = np.clip(probs, 0.0, 1.0)
    return probs.astype(np.float64).tolist()


def predict_image(sample: dict[str, Any]) -> list[float]:
    return predict_batch([sample])[0]
