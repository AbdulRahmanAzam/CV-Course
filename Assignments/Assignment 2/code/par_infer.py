"""Shared Track 1/2 inference: threaded image loading, fp16 CLIP ViT, flip TTA."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from par_model import CLIP_MEAN, CLIP_STD, IMG_H, IMG_W, PARNet

HERE = os.path.dirname(os.path.abspath(__file__))


class Predictor:
    def __init__(self) -> None:
        self.t_start = time.time()
        self.cfg = json.load(open(os.path.join(HERE, "assets", "config.json")))
        self.budget = float(self.cfg.get("time_budget", 1e9))  # seconds for the whole run
        self.expected_n = self.cfg.get("expected_n")  # total images over all calls, if known
        self.done, self.gpu_s, self.pass_imgs, self.t_first = 0, 0.0, 0, None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device.type == "cuda"
        archs = self.cfg["arch"].split(",")
        self.models = []
        for i, arch in enumerate(archs):
            name = "weights.pt" if len(archs) == 1 else f"weights_{i}.pt"
            model = PARNet(arch, drop_path=0.0)
            sd = torch.load(os.path.join(HERE, "assets", name), map_location="cpu")
            model.load_state_dict({k: v.float() for k, v in sd.items()})
            model.eval().to(self.device)
            if self.half:
                model.half()
            self.models.append(model)
        # relative forward cost and logit-averaging weight per model (ViT-L ~4x ViT-B)
        self.cost = [float(c) for c in self.cfg.get("model_cost", [1.0] * len(archs))]
        self.weight = [float(w) for w in self.cfg.get("model_weight", [1.0] * len(archs))]
        self.bias = torch.tensor(self.cfg.get("bias", [0.0] * 40), dtype=torch.float32)
        self.mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(CLIP_STD).view(1, 3, 1, 1).to(self.device)
        self.pool = ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 4) * 2))
        torch.set_grad_enabled(False)
        print(f"[submission] {self.cfg['arch']} on {self.device}", flush=True)

    @staticmethod
    def _load(path: str) -> np.ndarray:
        img = Image.open(path).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    def _units(self, n_models: int, flip: bool) -> float:
        return sum(self.cost[:n_models]) * (2 if flip else 1)

    def _record(self, n: int, units: float, gpu_s: float) -> None:
        self.done += n
        self.gpu_s += gpu_s
        self.pass_imgs += n * units

    def _mode(self) -> tuple[int, bool]:
        """Most expensive (models, flip) setting whose projected finish fits the budget.
        Models are dropped from the end of the list, so list the strongest first."""
        m = len(self.models)
        modes = sorted(((n, f) for n in range(m, 0, -1) for f in (True, False)),
                       key=lambda nf: (-self._units(*nf), -nf[0]))
        now = time.time()
        if self.t_first is None:
            self.t_first = now
        if self.pass_imgs == 0 or self.budget >= 1e9:
            return modes[0]
        total = self.expected_n or self._call_n
        remaining = max(total - self.done, 0)
        per_unit = self.gpu_s / self.pass_imgs
        other = max(now - self.t_first - self.gpu_s, 0.0) / max(self.done, 1)
        for n_models, flip in modes:
            if now - self.t_start + remaining * (other + per_unit * self._units(n_models, flip)) <= self.budget:
                return n_models, flip
        return modes[-1]

    def _forward(self, x: torch.Tensor, n_models: int, flip: bool) -> torch.Tensor:
        views = [x, torch.flip(x, dims=[3])] if flip else [x]
        w = self.weight[:n_models]
        lo = sum(wi * m(v).float() for wi, m in zip(w, self.models[:n_models]) for v in views)
        return lo / (sum(w) * len(views))

    def logits(self, paths: list[str], bs: int = 256) -> np.ndarray:
        """Average logits over models and flips. Keeps the whole run inside a time budget:
        when the projected total would overrun, it drops the flip view and then extra models."""
        out = []
        self._call_n = self.done + len(paths)
        chunks = [paths[i:i + bs] for i in range(0, len(paths), bs)]
        nxt = self.pool.map(self._load, chunks[0]) if chunks else None
        for ci in range(len(chunks)):
            arr = np.stack(list(nxt))
            if ci + 1 < len(chunks):
                nxt = self.pool.map(self._load, chunks[ci + 1])
            x = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.mean) / self.std
            if self.half:
                x = x.half()
            n_models, flip = self._mode()
            t1 = time.time()
            out.append(self._forward(x, n_models, flip).cpu())
            if self.half:
                torch.cuda.synchronize()
            self._record(len(arr), self._units(n_models, flip), time.time() - t1)
            if ci % 50 == 0:
                print(f"[submission] {ci * bs}/{len(paths)} mode={n_models}x{'flip' if flip else 'noflip'} "
                      f"{time.time() - self.t_start:.0f}s", flush=True)
        if not out:
            return np.zeros((0, 40), np.float32)
        return (torch.cat(out) + self.bias).numpy()
