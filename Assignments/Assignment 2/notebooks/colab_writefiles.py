import os
os.makedirs('/content/code', exist_ok=True)
F = {}
F['pack.py'] = r'''"""Build + smoke-test Codabench submission zips (run in Colab).

python pack.py t1 --weights /content/out/t1/ema.pt --calib /content/out/t1/calib.json
python pack.py t2 --weights /content/out/t1/ema.pt --calib /content/out/t1/calib.json
python pack.py t3 --weights /content/out/t3/best.pt
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
META = {
    "t1": "/content/upar12/examples/task1/sample_code_submission/metadata.yaml",
    "t2": "/content/upar12/examples/task2/sample_code_submission/metadata.yaml",
    "t3": "/content/upar3/examples/task3/vitpose_submission/metadata.yaml",
}
FILES = {
    "t1": {"t1_run.py": "run.py", "par_infer.py": "par_infer.py", "par_model.py": "par_model.py"},
    "t2": {"t2_run.py": "run.py", "par_infer.py": "par_infer.py", "par_model.py": "par_model.py"},
    "t3": {"t3_run.py": "run.py", "t3_infer.py": "t3_infer.py", "vitpose.py": "vitpose.py"},
}


def build(track: str, weights: str, cfg: dict, out_root: str) -> str:
    d = os.path.join(out_root, track)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "assets"))
    for src, dst in FILES[track].items():
        shutil.copy(os.path.join(CODE, src), os.path.join(d, dst))
    shutil.copy(META[track], os.path.join(d, "metadata.yaml"))
    ws = weights.split(",")
    for i, w in enumerate(ws):
        shutil.copy(w, os.path.join(d, "assets", "weights.pt" if len(ws) == 1 else f"weights_{i}.pt"))
    json.dump(cfg, open(os.path.join(d, "assets", "config.json"), "w"))
    return d


def load_run(d: str):
    for m in ["run", "par_infer", "par_model", "t3_infer", "vitpose"]:
        sys.modules.pop(m, None)
    sys.path.insert(0, d)
    try:
        return importlib.import_module("run")
    finally:
        sys.path.remove(d)


def read_gt(path: str):
    names, rows = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.strip().split(",")
        names.append(p[0])
        rows.append([int(v) for v in p[1:]])
    return names, np.array(rows)


def test_t1(d: str, n: int) -> None:
    sys.path.insert(0, CODE)
    from par_metrics import par_scores_by_dataset
    run = load_run(d)
    names, y = read_gt("/content/upar12/data/annotations/task1/val/gt.csv")
    idx = np.random.RandomState(1).permutation(len(names))[:n]
    attr = [l.strip() for l in open("/content/upar12/data/annotations/task1/val/gt.csv").readline()[1:].split(",")][1:]
    samples = [{"index": i, "image": names[j], "image_path": "/content/data/" + names[j],
                "attribute_names": attr} for i, j in enumerate(idx)]
    t0 = time.time()
    run.load_model()
    out = []
    bs = getattr(run, "BATCH_SIZE", 32)
    for s in range(0, len(samples), bs):
        out += run.predict_batch(samples[s:s + bs])
    dt = time.time() - t0
    p = np.array(out)
    assert p.shape == (len(samples), 40) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    groups = np.array([names[j].split("/")[0] for j in idx])
    print(f"T1 test {len(samples)} imgs {dt:.1f}s ({len(samples) / dt:.0f} img/s)",
          par_scores_by_dataset(p > 0.5, y[idx], groups), flush=True)


def test_t2(d: str, n: int) -> None:
    sys.path.insert(0, CODE)
    from par_metrics import retrieval_scores
    run = load_run(d)
    names, y = read_gt("/content/upar12/data/annotations/task2/val/gt.csv")
    q = np.loadtxt("/content/upar12/data/annotations/task2/val/queries.csv", delimiter=",",
                   comments="#")
    gidx = np.random.RandomState(2).permutation(len(names))[:n]
    gy = y[gidx]
    keys = {tuple(r) for r in gy}
    qs = np.array([r for r in q if tuple(r.astype(int)) in keys])[:500]
    sample = {"attribute_names": [str(i) for i in range(40)], "queries": qs.astype(int).tolist(),
              "gallery": [{"index": i, "image": names[j], "image_path": "/content/data/" + names[j]}
                          for i, j in enumerate(gidx)]}
    t0 = time.time()
    run.load_model()
    res = run.rank_gallery(sample)
    dt = time.time() - t0
    dist = np.asarray(res["distances"])
    assert dist.shape == (len(qs), len(gidx)) and np.isfinite(dist).all()
    print(f"T2 test {len(qs)}q x {len(gidx)}g {dt:.1f}s", retrieval_scores(dist, qs, gy), flush=True)


def test_t3(d: str, n: int) -> None:
    run = load_run(d)
    data = json.load(open("/content/upar3/data/annotations/specialization/train_upar_all.json"))
    ims = data["images"][-n:]
    by = {}
    for a in data["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    t0 = time.time()
    run.load_model()
    for im in ims:
        anns = by.get(im["id"], [])
        s = {"image_id": im["id"], "file_name": im["file_name"],
             "image_path": "/content/t3data/" + im["file_name"], "width": im["width"],
             "height": im["height"], "boxes": [a["bbox"] for a in anns],
             "box_ids": [a["id"] for a in anns]}
        out = run.predict_image(s)
        assert len(out["keypoints"]) == len(anns) and all(len(k) == 17 for k in out["keypoints"])
    dt = time.time() - t0
    print(f"T3 test {len(ims)} imgs {dt:.1f}s ({len(ims) / dt:.1f} img/s) sample {out}", flush=True)


def zip_dir(d: str) -> str:
    z = d.rstrip("/") + ".zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
        for root, _, files in os.walk(d):
            for f in files:
                if "__pycache__" in root:
                    continue
                p = os.path.join(root, f)
                zf.write(p, os.path.relpath(p, d))
    print("zip", z, f"{os.path.getsize(z) / 1e6:.0f} MB", flush=True)
    return z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("track", choices=["t1", "t2", "t3"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default="/content/subs")
    args = ap.parse_args()
    if args.track == "t3":
        cfg = {"arch": args.arch or "dense-large"}
    else:
        c = json.load(open(args.calib)) if args.calib else {}
        cfg = {"arch": args.arch or "clip-b16", "bias": c.get("t1_bias", [0.0] * 40)}
        if "t2" in c:
            cfg.update({"t2_use_bias": c["t2"]["use_bias"], "t2_temp": c["t2"]["temp"],
                        "t2_alpha": c["t2"]["alpha"]})
    d = build(args.track, args.weights, cfg, args.out)
    {"t1": test_t1, "t2": test_t2, "t3": test_t3}[args.track](d, args.n)
    zip_dir(d)


if __name__ == "__main__":
    main()
'''
F['par_infer.py'] = r'''"""Shared Track 1/2 inference: threaded image loading, fp16 CLIP ViT, flip TTA."""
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
        self.cfg = json.load(open(os.path.join(HERE, "assets", "config.json")))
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

    def logits(self, paths: list[str], bs: int = 256) -> np.ndarray:
        out = []
        t0 = time.time()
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
            xf = torch.flip(x, dims=[3])
            lo = sum(m(x).float() + m(xf).float() for m in self.models)
            out.append((lo / (2 * len(self.models))).cpu())
            if ci % 50 == 0:
                print(f"[submission] {ci * bs}/{len(paths)} {time.time() - t0:.0f}s", flush=True)
        if not out:
            return np.zeros((0, 40), np.float32)
        return (torch.cat(out) + self.bias).numpy()
'''
F['par_metrics.py'] = r'''"""UPAR metrics: Track 1 Challenge_Avg (per-dataset mean) and Track 2 mADM/mAP."""
from __future__ import annotations

import numpy as np


def par_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred, gt: (N,40) binary."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = (pred & gt).sum(0)
    tn = (~pred & ~gt).sum(0)
    p = gt.sum(0)
    n = (~gt).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_acc = np.where(p > 0, tp / np.maximum(p, 1), 1.0)
        neg_acc = np.where(n > 0, tn / np.maximum(n, 1), 1.0)
    ma = float(np.mean((pos_acc + neg_acc) / 2))
    inter = (pred & gt).sum(1)
    union = (pred | gt).sum(1)
    np_ = pred.sum(1)
    ng = gt.sum(1)
    prec = np.where(np_ > 0, inter / np.maximum(np_, 1), 0.0).mean()
    rec = np.where(ng > 0, inter / np.maximum(ng, 1), 0.0).mean()
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    acc = np.where(union > 0, inter / np.maximum(union, 1), 0.0).mean()
    avg = 2 * ma * f1 / (ma + f1 + 1e-12)
    return {"Challenge_Avg": float(avg), "mA": ma, "Instance_F1": float(f1),
            "Instance_Prec": float(prec), "Instance_Rec": float(rec), "Instance_Acc": float(acc)}


def par_scores_by_dataset(pred: np.ndarray, gt: np.ndarray, groups: np.ndarray) -> dict:
    res = [par_scores(pred[groups == g], gt[groups == g]) for g in np.unique(groups)]
    return {k: float(np.mean([r[k] for r in res])) for k in res[0]}


def retrieval_scores(dist: np.ndarray, queries: np.ndarray, gallery_attr: np.ndarray) -> dict:
    """dist (Q,G) smaller=better; queries (Q,40); gallery_attr (G,40)."""
    q = queries.astype(np.float32)
    g = gallery_attr.astype(np.float32)
    adm, aps, r1 = [], [], []
    for i in range(len(q)):
        order = np.argsort(dist[i], kind="stable")
        agree = (g[order] == q[i]).sum(1) / 40.0
        correct = agree == 1.0
        if not correct.any():
            continue
        mean, mx = agree.mean(), agree.max()
        ndom = np.maximum(0.0, (agree - mean) / max(mx - mean, 1e-12))
        ranks = np.nonzero(correct)[0] + 1
        cs = np.cumsum(ndom)
        adm.append(float(np.mean(cs[ranks - 1] / ranks)))
        aps.append(float(np.mean(np.arange(1, len(ranks) + 1) / ranks)))
        r1.append(float(ranks[0] == 1))
    return {"mADM": float(np.mean(adm)), "mAP": float(np.mean(aps)), "Rank-1": float(np.mean(r1))}
'''
F['par_model.py'] = r'''"""CLIP ViT (timm parameter names) + attribute head, pure PyTorch.

Weights are initialised from timm vit_base_patch16_clip_224.openai during
training; at inference only torch is needed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

IMG_H, IMG_W = 256, 128
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class Attn(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, quick: bool) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = QuickGELU() if quick else nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, quick: bool, drop_path: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attn(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, dim * 4, quick)
        self.drop_path = drop_path

    def _dp(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path == 0.0:
            return x
        keep = 1.0 - self.drop_path
        return x * x.new_empty(x.shape[0], 1, 1).bernoulli_(keep) / keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._dp(self.attn(self.norm1(x)))
        return x + self._dp(self.mlp(self.norm2(x)))


ARCHS = {
    # name: (dim, depth, heads, patch, quick_gelu)
    "clip-b16": (768, 12, 12, 16, True),
    "clip-b16-gelu": (768, 12, 12, 16, False),
    "clip-l14": (1024, 24, 16, 14, True),
}


class PARNet(nn.Module):
    def __init__(self, arch: str = "clip-b16", num_attr: int = 40, drop_path: float = 0.1,
                 img_hw: tuple[int, int] = (IMG_H, IMG_W)) -> None:
        super().__init__()
        dim, depth, heads, patch, quick = ARCHS[arch]
        self.patch = patch
        self.grid = (img_hw[0] // patch, img_hw[1] // patch)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, patch, patch, bias=False)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid[0] * self.grid[1], dim))
        self.norm_pre = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([Block(dim, heads, quick, drop_path * i / max(depth - 1, 1))
                                     for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head_drop = nn.Dropout(0.1)
        self.head = nn.Linear(dim * 2, num_attr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(t.shape[0], -1, -1), t], 1) + self.pos_embed
        t = self.norm_pre(t)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t)
        feat = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)
        return self.head(self.head_drop(feat))


def load_timm_clip(model: PARNet, timm_name: str) -> None:
    import timm
    src = timm.create_model(timm_name, pretrained=True, num_classes=0).state_dict()
    sd = {}
    for k, v in src.items():
        if k == "pos_embed":
            cls, grid = v[:, :1], v[:, 1:]
            n = int(grid.shape[1] ** 0.5)
            grid = grid.reshape(1, n, n, -1).permute(0, 3, 1, 2)
            grid = F.interpolate(grid, size=model.grid, mode="bicubic", align_corners=False)
            v = torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(1, -1, grid.shape[1])], 1)
        sd[k] = v
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing", missing, "unexpected", unexpected, flush=True)
'''
F['t12_calib.py'] = r'''"""Calibrate Track 1 thresholds and pick the Track 2 distance on the val split.

python t12_calib.py --ann ANN --logits OUT/val_logits.npy --out OUT/calib.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from par_metrics import par_scores_by_dataset, retrieval_scores
from t1_train import group_of, read_gt


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _avg_for_column(pred: np.ndarray, y: np.ndarray, gids: list, j: int, cand: np.ndarray) -> np.ndarray:
    """Challenge_Avg (mean over datasets) for every candidate column-j prediction.
    cand: (K, N) bool. Only column j changes, so everything else is precomputed."""
    out = np.zeros(len(cand))
    yb = y.astype(bool)
    for g in gids:
        pg, yg, cg = pred[g], yb[g], cand[:, g]
        others = [k for k in range(y.shape[1]) if k != j]
        tp = (pg[:, others] & yg[:, others]).sum(0)
        tn = (~pg[:, others] & ~yg[:, others]).sum(0)
        P = yg[:, others].sum(0)
        Nn = (~yg[:, others]).sum(0)
        acc_o = (np.where(P > 0, tp / np.maximum(P, 1), 1.0) + np.where(Nn > 0, tn / np.maximum(Nn, 1), 1.0)) / 2
        yj = yg[:, j]
        pj, nj = yj.sum(), (~yj).sum()
        tpj = (cg & yj).sum(1)
        tnj = (~cg & ~yj).sum(1)
        acc_j = (np.where(pj > 0, tpj / max(pj, 1), 1.0) + np.where(nj > 0, tnj / max(nj, 1), 1.0)) / 2
        ma = (acc_o.sum() + acc_j) / y.shape[1]
        inter0 = (pg[:, others] & yg[:, others]).sum(1)
        np0 = pg[:, others].sum(1)
        ng = yg.sum(1)
        inter = inter0[None] + (cg & yj[None])
        npred = np0[None] + cg
        prec = np.where(npred > 0, inter / np.maximum(npred, 1), 0.0).mean(1)
        rec = np.where(ng[None] > 0, inter / np.maximum(ng[None], 1), 0.0).mean(1)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        out += 2 * ma * f1 / (ma + f1 + 1e-12)
    return out / len(gids)


def tune_bias(logits: np.ndarray, y: np.ndarray, groups: np.ndarray, rounds: int = 3) -> np.ndarray:
    bias = np.zeros(logits.shape[1], dtype=np.float32)
    grid = np.linspace(-2.5, 2.5, 51)
    gids = [np.nonzero(groups == g)[0] for g in np.unique(groups)]
    for r in range(rounds):
        for j in range(logits.shape[1]):
            pred = logits + bias > 0
            cand = (logits[:, j][None] + grid[:, None]) > 0
            scores = _avg_for_column(pred, y, gids, j, cand)
            top = np.nonzero(scores >= scores.max() - 1e-9)[0]
            bias[j] = grid[top[np.argmin(np.abs(grid[top]))]]  # ties -> smallest shift
        best = par_scores_by_dataset(logits + bias > 0, y, groups)["Challenge_Avg"]
        print("round", r, "best", round(best, 4), flush=True)
    return bias


def distances(probs: np.ndarray, q: np.ndarray, alpha: float) -> np.ndarray:
    p = np.clip(probs, 1e-4, 1 - 1e-4)
    l1 = p.sum(1)[None, :] + q @ (1 - 2 * p).T
    lp, ln = np.log(p), np.log(1 - p)
    nll = -(q @ lp.T + (1 - q) @ ln.T)
    return alpha * l1 + (1 - alpha) * nll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--logits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_queries", type=int, default=1500)
    args = ap.parse_args()

    names, y = read_gt(os.path.join(args.ann, "task1/val/gt.csv"))
    logits = np.load(args.logits)
    groups = group_of(names)
    base = par_scores_by_dataset(logits > 0, y, groups)
    print("T1 val @0.5", base, flush=True)
    # cross-dataset check: tune on two source datasets, score the third (unseen-domain proxy)
    shrink_scores = {s: [] for s in (0.0, 0.5, 0.75, 1.0)}
    for held in np.unique(groups):
        tr, te = groups != held, groups == held
        b = tune_bias(logits[tr], y[tr], groups[tr], rounds=2)
        for s in shrink_scores:
            r = par_scores_by_dataset(logits[te] + s * b > 0, y[te], groups[te])["Challenge_Avg"]
            shrink_scores[s].append(r)
        print("held-out", held, {s: round(v[-1], 4) for s, v in shrink_scores.items()}, flush=True)
    mean_by_s = {s: float(np.mean(v)) for s, v in shrink_scores.items()}
    shrink = max(mean_by_s, key=mean_by_s.get)
    print("cross-dataset mean by shrink", mean_by_s, "-> shrink", shrink, flush=True)
    bias = tune_bias(logits, y, groups) * shrink
    tuned = par_scores_by_dataset(logits + bias > 0, y, groups)
    print("T1 val tuned", tuned, flush=True)

    # Track 2: gallery = task2 val gt, queries = task2 val queries
    g_names, g_y = read_gt(os.path.join(args.ann, "task2/val/gt.csv"))
    idx = {n: i for i, n in enumerate(names)}
    sel = np.array([idx[n] for n in g_names])
    g_logits = logits[sel]
    queries = np.loadtxt(os.path.join(args.ann, "task2/val/queries.csv"), delimiter=",",
                         comments="#", dtype=np.float32)
    rng = np.random.RandomState(0)
    qs = queries[rng.permutation(len(queries))[:args.max_queries]]
    best = None
    for use_bias in (False, True):
        for temp in (0.5, 0.75, 1.0, 1.5, 2.0):
            lo = (g_logits + (bias if use_bias else 0)) / temp
            probs = sigmoid(lo)
            for alpha in (1.0, 0.7, 0.4, 0.0):
                r = retrieval_scores(distances(probs, qs, alpha), qs, g_y)
                print(f"T2 bias={use_bias} T={temp} alpha={alpha} {r}", flush=True)
                if best is None or r["mADM"] > best[0]["mADM"]:
                    best = (r, use_bias, temp, alpha)
    print("T2 best", best, flush=True)
    json.dump({"t1_bias": bias.tolist(), "t1_val_base": base, "t1_val_tuned": tuned,
               "t1_cross_dataset": {str(k): v for k, v in mean_by_s.items()},
               "t2": {"scores": best[0], "use_bias": best[1], "temp": best[2], "alpha": best[3]}},
              open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
'''
F['t1_run.py'] = r'''"""Track 1 submission: CLIP ViT attribute model with calibrated per-attribute bias."""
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
'''
F['t1_train.py'] = r'''"""Fine-tune CLIP ViT on UPAR attributes (Track 1, reused for Track 2).

python t1_train.py --data /content/data --ann /content/upar12/data/annotations --out OUT [--trainval]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from par_metrics import par_scores_by_dataset
from par_model import CLIP_MEAN, CLIP_STD, IMG_H, IMG_W, PARNet, load_timm_clip


def read_gt(path: str) -> tuple[list[str], np.ndarray]:
    names, rows = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split(",")
            names.append(parts[0])
            rows.append([int(v) for v in parts[1:]])
    return names, np.array(rows, dtype=np.float32)


def group_of(names: list[str]) -> np.ndarray:
    return np.array([n.split("/")[0] for n in names])


class LowRes:
    def __call__(self, img: Image.Image) -> Image.Image:
        r = random.random()
        if r < 0.25:
            w, h = img.size
            f = random.uniform(0.3, 0.7)
            img = img.resize((max(8, int(w * f)), max(16, int(h * f))), Image.BILINEAR)
        elif r < 0.35:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
        return img


class AttrSet(Dataset):
    def __init__(self, root: str, names: list[str], labels: np.ndarray, train: bool) -> None:
        self.root, self.names, self.labels = root, names, labels
        norm = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(CLIP_MEAN, CLIP_STD)]
        if train:
            self.tf = T.Compose([
                LowRes(),
                T.Resize((IMG_H, IMG_W)),
                T.RandomHorizontalFlip(),
                T.Pad(10, padding_mode="edge"),
                T.RandomCrop((IMG_H, IMG_W)),
                T.RandomApply([T.ColorJitter(0.3, 0.3, 0.1, 0.0)], p=0.5),
                *norm,
                T.RandomErasing(p=0.3, scale=(0.02, 0.15), value=0),
            ])
        else:
            self.tf = T.Compose([T.Resize((IMG_H, IMG_W)), *norm])

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        img = Image.open(os.path.join(self.root, self.names[i])).convert("RGB")
        return self.tf(img), torch.from_numpy(self.labels[i])


def param_groups(model: PARNet, lr: float, head_lr: float, decay: float, wd: float):
    depth = len(model.blocks)
    groups = {}
    for n, p in model.named_parameters():
        if n.startswith("head"):
            lid, base = depth + 1, head_lr
        elif n.startswith("blocks."):
            lid, base = int(n.split(".")[1]) + 1, lr
        elif n.startswith("norm."):
            lid, base = depth, lr
        else:
            lid, base = 0, lr
        scale = 1.0 if n.startswith("head") else decay ** (depth - lid)
        no_wd = p.ndim == 1 or n in ("cls_token", "pos_embed")
        key = (lid, no_wd, n.startswith("head"))
        if key not in groups:
            groups[key] = {"params": [], "base_lr": base * scale, "lr": base * scale,
                           "weight_decay": 0.0 if no_wd else wd}
        groups[key]["params"].append(p)
    return list(groups.values())


@torch.no_grad()
def predict_logits(model, dl, device) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            lo = model(x).float() + model(torch.flip(x, dims=[3])).float()
        out.append((lo / 2).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="clip-b16")
    ap.add_argument("--timm", default="vit_base_patch16_clip_quickgelu_224.openai")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--layer_decay", type=float, default=0.75)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--pos_weight_pow", type=float, default=0.5)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--trainval", action="store_true")
    ap.add_argument("--max_hours", type=float, default=99)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(0)
    torch.manual_seed(0)
    device = torch.device("cuda")

    tr_names, tr_y = read_gt(os.path.join(args.ann, "task1/train/gt.csv"))
    va_names, va_y = read_gt(os.path.join(args.ann, "task1/val/gt.csv"))
    if args.trainval:
        tr_names, tr_y = tr_names + va_names, np.concatenate([tr_y, va_y])
    print(f"train {len(tr_names)} val {len(va_names)}", flush=True)

    model = PARNet(args.arch).to(device)
    load_timm_clip(model, args.timm)
    model.to(device)
    rate = tr_y.mean(0).clip(1e-3, 1 - 1e-3)
    w_pos = torch.tensor(np.exp(1 - rate) ** args.pos_weight_pow, device=device)
    w_neg = torch.tensor(np.exp(rate) ** args.pos_weight_pow, device=device)
    with torch.no_grad():  # start the head at the prior
        model.head.bias.copy_(torch.tensor(np.log(rate / (1 - rate)), device=device))
        model.head.weight.mul_(0.1)

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    dl = DataLoader(AttrSet(args.data, tr_names, tr_y, True), batch_size=args.bs, shuffle=True,
                    num_workers=args.workers, drop_last=True, pin_memory=True,
                    persistent_workers=True)
    vdl = DataLoader(AttrSet(args.data, va_names, va_y, False), batch_size=256,
                     num_workers=args.workers, pin_memory=True)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.head_lr, args.layer_decay, args.wd))
    scaler = torch.cuda.amp.GradScaler()
    total = args.epochs * len(dl)
    warm = len(dl) // 2
    step, t0 = 0, time.time()
    groups = group_of(va_names)
    for ep in range(args.epochs):
        model.train()
        run = 0.0
        for it, (x, y) in enumerate(dl):
            s = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * s
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            ys = y * (1 - args.smooth) + 0.5 * args.smooth
            wt = torch.where(y > 0.5, w_pos, w_neg)
            loss = F.binary_cross_entropy_with_logits(logits.float(), ys, weight=wt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            d = min(args.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            run += loss.item()
            if it % 200 == 0:
                print(f"ep {ep} it {it}/{len(dl)} loss {run / (it + 1):.4f} "
                      f"{(time.time() - t0) / 3600:.2f}h", flush=True)
            if (time.time() - t0) / 3600 > args.max_hours:
                break
        sd = {k: v.half() for k, v in ema.state_dict().items()}
        torch.save(sd, os.path.join(args.out, "ema.pt"))
        logits = predict_logits(ema, vdl, device)
        np.save(os.path.join(args.out, "val_logits.npy"), logits)
        res = par_scores_by_dataset(logits > 0, va_y, groups)
        print(f"EPOCH {ep} val@0.5 {json.dumps({k: round(v, 4) for k, v in res.items()})}", flush=True)
        json.dump({"epoch": ep, "val": res, "trainval": args.trainval, "arch": args.arch},
                  open(os.path.join(args.out, "status.json"), "w"))
        if (time.time() - t0) / 3600 > args.max_hours:
            break
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
'''
F['t2_run.py'] = r'''"""Track 2 submission: calibrated attribute probabilities, L1/NLL distance mix."""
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
'''
F['t3_infer.py'] = r'''"""Track 3 inference helpers: box warp, flip TTA, DARK decoding.

Only numpy + torch + PIL, so the same file runs in training (validation) and in
the Codabench container. Coordinate convention: input pixel x' = (W-1)/sw*(x-cx)
+ (W-1)/2 and heatmap h = x'*(Wh-1)/(W-1), which makes horizontal flipping exact.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IN_W, IN_H = 192, 256
PADDING = 1.25
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FLIP_PAIRS = [(3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
SCORE_JOINTS = [0, 1, 2] + list(range(5, 17))  # ears are never annotated
DARK_KERNEL = 11


def flip_index() -> list[int]:
    idx = list(range(17))
    for a, b in FLIP_PAIRS:
        idx[a], idx[b] = b, a
    return idx


def box_to_center_size(box, padding: float = PADDING) -> tuple[np.ndarray, np.ndarray]:
    x, y, w, h = [float(v) for v in box[:4]]
    aspect = IN_W / IN_H
    center = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float32)
    if w > aspect * h:
        h = w / aspect
    elif w < aspect * h:
        w = h * aspect
    return center, np.array([w * padding, h * padding], dtype=np.float32)


def affine(center: np.ndarray, size: np.ndarray, rot_deg: float = 0.0) -> np.ndarray:
    """2x3 matrix mapping image coords to network-input coords."""
    sx = (IN_W - 1.0) / size[0]
    sy = (IN_H - 1.0) / size[1]
    r = np.deg2rad(rot_deg)
    c, s = np.cos(r), np.sin(r)
    a = np.array([[sx * c, -sx * s], [sy * s, sy * c]], dtype=np.float64)
    t = np.array([(IN_W - 1.0) / 2, (IN_H - 1.0) / 2]) - a @ center.astype(np.float64)
    return np.hstack([a, t[:, None]]).astype(np.float32)


def warp_torch(image: torch.Tensor, mats: np.ndarray) -> torch.Tensor:
    """image (3,H,W) float on device, mats (N,2,3) img->input. Returns (N,3,IN_H,IN_W),
    zeros outside the image (bilinear)."""
    _, h, w = image.shape
    n = mats.shape[0]
    full = np.concatenate([mats, np.tile([[[0, 0, 1]]], (n, 1, 1))], axis=1)
    inv = np.linalg.inv(full.astype(np.float64))[:, :2]  # input -> image
    ys, xs = np.meshgrid(np.arange(IN_H), np.arange(IN_W), indexing="ij")
    grid = np.stack([xs, ys, np.ones_like(xs)], -1).reshape(-1, 3).astype(np.float64)
    src = np.einsum("nij,pj->npi", inv, grid)  # (n, P, 2) in image pixels
    gx = src[..., 0] * 2.0 / (w - 1) - 1.0 if w > 1 else src[..., 0] * 0
    gy = src[..., 1] * 2.0 / (h - 1) - 1.0 if h > 1 else src[..., 1] * 0
    g = torch.from_numpy(np.stack([gx, gy], -1).reshape(n, IN_H, IN_W, 2).astype(np.float32))
    g = g.to(image.device)
    return F.grid_sample(image[None].expand(n, -1, -1, -1), g, mode="bilinear",
                         padding_mode="zeros", align_corners=True)


def _gaussian_blur(hm: np.ndarray, k: int) -> np.ndarray:
    r = (k - 1) // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    ker = np.exp(-0.5 / (0.8 * 0.8) * x * x)
    ker = (ker / ker.sum()).astype(np.float32)
    t = torch.from_numpy(hm.astype(np.float32))
    b, j, hh, ww = t.shape
    t = t.reshape(b * j, 1, hh, ww)
    t = F.pad(t, (r, r, r, r), mode="reflect" if min(hh, ww) > r else "replicate")
    kt = torch.from_numpy(ker)
    t = F.conv2d(t, kt.view(1, 1, 1, -1))
    t = F.conv2d(t, kt.view(1, 1, -1, 1))
    return t.reshape(b, j, hh, ww).numpy()


def decode(heatmaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DARK sub-pixel decoding. Returns heatmap-space coords (B,J,2) and maxvals (B,J)."""
    b, j, h, w = heatmaps.shape
    flat = heatmaps.reshape(b, j, -1)
    idx = flat.argmax(2)
    maxv = flat.max(2)
    coords = np.stack([idx % w, idx // w], -1).astype(np.float32)
    blurred = np.log(np.clip(_gaussian_blur(heatmaps, DARK_KERNEL), 1e-3, 50.0))
    pad = np.pad(blurred, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    px = coords[..., 0].astype(np.int64) + 1
    py = coords[..., 1].astype(np.int64) + 1
    bi = np.arange(b)[:, None]
    ji = np.arange(j)[None, :]

    def at(dy: int, dx: int) -> np.ndarray:
        return pad[bi, ji, py + dy, px + dx]

    c0 = at(0, 0)
    dx = 0.5 * (at(0, 1) - at(0, -1))
    dy = 0.5 * (at(1, 0) - at(-1, 0))
    dxx = at(0, 1) - 2 * c0 + at(0, -1)
    dyy = at(1, 0) - 2 * c0 + at(-1, 0)
    dxy = 0.25 * (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1))
    det = dxx * dyy - dxy * dxy
    ok = np.abs(det) > 1e-6
    safe = np.where(ok, det, 1.0)
    ox = np.where(ok, (dyy * dx - dxy * dy) / safe, 0.0)
    oy = np.where(ok, (dxx * dy - dxy * dx) / safe, 0.0)
    ox = np.clip(ox, -1.0, 1.0)
    oy = np.clip(oy, -1.0, 1.0)
    coords[..., 0] -= ox
    coords[..., 1] -= oy
    return coords, maxv


@torch.no_grad()
def run_model(model, crops: torch.Tensor, flip: bool = True) -> torch.Tensor:
    """crops (N,3,H,W) normalized. Returns heatmaps (N,17,h,w) float32."""
    hm = model(crops).float()
    if flip:
        hf = model(torch.flip(crops, dims=[3])).float()
        hf = torch.flip(hf, dims=[3])[:, flip_index()]
        hm = 0.5 * (hm + hf)
    return hm


@torch.no_grad()
def predict_boxes(model, image_rgb: np.ndarray, boxes, device, flip: bool = True,
                  half: bool = True) -> tuple[list, list]:
    """image_rgb uint8 (H,W,3). Returns per-box 17x3 keypoints and scores."""
    if len(boxes) == 0:
        return [], []
    img = torch.from_numpy(np.ascontiguousarray(image_rgb)).to(device).permute(2, 0, 1).float()
    img = img / 255.0
    centers, sizes, mats = [], [], []
    for box in boxes:
        c, s = box_to_center_size(box)
        centers.append(c)
        sizes.append(s)
        mats.append(affine(c, s))
    crops = warp_torch(img, np.stack(mats))
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    crops = (crops - mean) / std
    if half:
        crops = crops.half()
    hm = run_model(model, crops, flip).cpu().numpy()
    coords, maxv = decode(hm)
    hh, ww = hm.shape[2:]
    kps, scores = [], []
    for i in range(len(boxes)):
        inp = coords[i] * np.array([(IN_W - 1.0) / (ww - 1.0), (IN_H - 1.0) / (hh - 1.0)],
                                   dtype=np.float32)
        m = np.vstack([mats[i], [0, 0, 1]]).astype(np.float64)
        inv = np.linalg.inv(m)[:2]
        xy = inp.astype(np.float64) @ inv[:, :2].T + inv[:, 2]
        kps.append([[float(x), float(y), 1.0] for x, y in xy])
        scores.append(float(np.mean(maxv[i, SCORE_JOINTS])))
    return kps, scores
'''
F['t3_run.py'] = r'''"""Track 3 submission: fine-tuned ViTPose+ (dense COCO expert), flip TTA, DARK."""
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
'''
F['t3_train.py'] = r'''"""Fine-tune ViTPose(+) on UPAR-Pose (PoseTrack18 17-slot layout).

python t3_train.py --data /content/t3data --anns a.json b.json --out /content/drive/MyDrive/upar/t3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from t3_infer import (IN_H, IN_W, MEAN, STD, FLIP_PAIRS, affine, box_to_center_size,
                      predict_boxes)
from vitpose import ViTPose, densify_plus

HM_W, HM_H = IN_W // 4, IN_H // 4
SIGMA = 2.0
EARS = (3, 4)
COCO_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
                        1.07, 1.07, .87, .87, .89, .89]) / 10.0


def load_anns(paths: list[str]) -> list[dict]:
    items, seen = [], set()
    for p in paths:
        d = json.load(open(p))
        imgs = {im["id"]: im for im in d["images"]}
        for a in d["annotations"]:
            im = dict(imgs[a["image_id"]])
            if im["file_name"].startswith("pa100k/images/") and im["file_name"].endswith(".png"):
                im["file_name"] = "peta/images/" + im["file_name"].rsplit("/", 1)[1]  # PETA mislabelled
            key = (im["file_name"],tuple(round(v, 1) for v in a["bbox"]))
            if key in seen or a.get("num_keypoints", 0) == 0:
                continue
            seen.add(key)
            items.append({"file": im["file_name"], "w": im["width"], "h": im["height"],
                          "bbox": a["bbox"], "kps": a["keypoints"], "area": a["area"]})
    return items


class PoseSet(Dataset):
    def __init__(self, items: list[dict], root: str, train: bool) -> None:
        self.items, self.root, self.train = items, root, train
        self.fidx = list(range(17))
        for a, b in FLIP_PAIRS:
            self.fidx[a], self.fidx[b] = b, a
        ys, xs = np.mgrid[0:HM_H, 0:HM_W]
        self.xs, self.ys = xs.astype(np.float32), ys.astype(np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        img = cv2.imread(os.path.join(self.root, it["file"]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        kps = np.array(it["kps"], dtype=np.float32).reshape(17, 3)
        x, y, w, h = [float(v) for v in it["bbox"]]
        rot = 0.0
        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1]
                W = img.shape[1]
                vis = kps[:, 2] > 0
                kps[vis, 0] = W - 1 - kps[vis, 0]
                kps = kps[self.fidx]
                x = W - x - w
            if random.random() < 0.3:  # low resolution, surveillance-like
                f = random.uniform(0.3, 0.8)
                hh, ww = img.shape[:2]
                small = cv2.resize(img, (max(4, int(ww * f)), max(4, int(hh * f))),
                                   interpolation=cv2.INTER_AREA)
                img = cv2.resize(small, (ww, hh), interpolation=cv2.INTER_LINEAR)
        center, size = box_to_center_size([x, y, w, h])
        if self.train:
            size = size * float(np.clip(np.random.randn() * 0.15 + 1.0, 0.75, 1.3))
            center = center + np.random.randn(2).astype(np.float32) * 0.04 * np.array([w, h])
            if random.random() < 0.5:
                rot = float(np.clip(np.random.randn() * 20, -40, 40))
        m = affine(center, size, rot)
        crop = cv2.warpAffine(np.ascontiguousarray(img), m, (IN_W, IN_H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        crop = crop.astype(np.float32) / 255.0
        if self.train:
            crop = crop * random.uniform(0.7, 1.3) + random.uniform(-0.1, 0.1)
            if random.random() < 0.2:
                crop = np.repeat(crop.mean(2, keepdims=True), 3, 2)
            if random.random() < 0.2:
                k = random.choice([3, 5])
                crop = cv2.GaussianBlur(crop, (k, k), 0)
            crop = np.clip(crop, 0, 1)
        crop = (crop - MEAN) / STD
        pts = kps[:, :2] @ m[:, :2].T + m[:, 2]
        pts = pts * np.array([(HM_W - 1) / (IN_W - 1), (HM_H - 1) / (IN_H - 1)], dtype=np.float32)
        target = np.zeros((17, HM_H, HM_W), np.float32)
        weight = np.zeros(17, np.float32)
        for j in range(17):
            if kps[j, 2] <= 0 or j in EARS:
                continue
            px, py = pts[j]
            if px < -1 or py < -1 or px > HM_W or py > HM_H:
                continue
            target[j] = np.exp(-((self.xs - px) ** 2 + (self.ys - py) ** 2) / (2 * SIGMA ** 2))
            weight[j] = 1.0
        return (torch.from_numpy(crop.transpose(2, 0, 1).copy()), torch.from_numpy(target),
                torch.from_numpy(weight))


def param_groups(model: ViTPose, base_lr: float, decay: float, wd: float):
    depth = len(model.backbone.encoder.layer)
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("backbone.embeddings"):
            lid = 0
        elif n.startswith("backbone.encoder.layer."):
            lid = int(n.split(".")[3]) + 1
        else:
            lid = depth + 1
        no_wd = p.ndim == 1 or "position_embeddings" in n
        scale = decay ** (depth + 1 - lid)
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "lr": base_lr * scale, "base_lr": base_lr * scale,
                           "weight_decay": 0.0 if no_wd else wd}
        groups[key]["params"].append(p)
    return list(groups.values())


def evaluate(model, items: list[dict], root: str, device) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    model.eval()
    images, anns, results = [], [], []
    for i, it in enumerate(items):
        img = cv2.cvtColor(cv2.imread(os.path.join(root, it["file"])), cv2.COLOR_BGR2RGB)
        with torch.autocast("cuda", dtype=torch.float16):
            kps, scores = predict_boxes(model, img, [it["bbox"]], device, flip=True, half=False)
        images.append({"id": i + 1, "width": it["w"], "height": it["h"], "file_name": it["file"]})
        g = list(it["kps"])
        for j in EARS:
            g[3 * j:3 * j + 3] = [0, 0, 0]
        anns.append({"id": i + 1, "image_id": i + 1, "category_id": 1, "bbox": it["bbox"],
                     "area": it["area"], "iscrowd": 0, "keypoints": g,
                     "num_keypoints": int(sum(1 for j in range(17) if g[3 * j + 2] > 0))})
        results.append({"image_id": i + 1, "category_id": 1, "score": scores[0],
                        "keypoints": [v for kp in kps[0] for v in kp]})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns,
                  "categories": [{"id": 1, "name": "person", "keypoints": [str(k) for k in range(17)],
                                  "skeleton": []}]}
    gt.createIndex()
    dt = gt.loadRes(results)
    ev = COCOeval(gt, dt, "keypoints")
    ev.params.kpt_oks_sigmas = COCO_SIGMAS
    ev.params.maxDets = [20]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--anns", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf", default="usyd-community/vitpose-plus-large")
    ap.add_argument("--arch", default="dense-large")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--layer_decay", type=float, default=0.8)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--val", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_hours", type=float, default=99)
    ap.add_argument("--freeze", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(0)
    np.random.seed(0)
    device = torch.device("cuda")

    items = load_anns(args.anns)
    random.Random(0).shuffle(items)
    val, train = items[:args.val], items[args.val:]
    if args.val == 0:
        train = items
    print(f"train {len(train)} val {len(val)}", flush=True)

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    sd = densify_plus(load_file(hf_hub_download(args.hf, "model.safetensors")))
    model = ViTPose(args.arch, drop_path=args.drop_path)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing", missing, "unexpected", unexpected, flush=True)
    if args.freeze > 0:  # freeze patch embedding + the first N blocks to fit big models on 16 GB
        for p in model.backbone.embeddings.parameters():
            p.requires_grad_(False)
        for layer in model.backbone.encoder.layer[:args.freeze]:
            for p in layer.parameters():
                p.requires_grad_(False)
    model.to(device)

    if val:
        base = evaluate(model, val[:500], args.data, device)
        print("zero-shot (COCO head slots) AP", base, flush=True)

    dl = DataLoader(PoseSet(train, args.data, True), batch_size=args.bs, shuffle=True,
                    num_workers=args.workers, drop_last=True, pin_memory=True,
                    persistent_workers=True)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.layer_decay, args.wd),
                            betas=(0.9, 0.999))
    scaler = torch.cuda.amp.GradScaler()
    total = args.epochs * len(dl)
    warm = min(500, total // 10)
    step, t0, best = 0, time.time(), -1.0
    for ep in range(args.epochs):
        model.train()
        run = 0.0
        for it_, (x, tgt, w) in enumerate(dl):
            lr_scale = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_scale
            x, tgt, w = x.to(device, non_blocking=True), tgt.to(device), w.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            loss = (((out.float() - tgt) ** 2).mean((2, 3)) * w).sum() / w.sum().clamp(min=1) * 1000
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            run += loss.item()
            if it_ % 100 == 0:
                el = (time.time() - t0) / 3600
                print(f"ep {ep} it {it_}/{len(dl)} loss {run / (it_ + 1):.4f} "
                      f"lr {opt.param_groups[-1]['lr']:.2e} {el:.2f}h", flush=True)
            if (time.time() - t0) / 3600 > args.max_hours:
                break
        sd_out = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
        torch.save(sd_out, os.path.join(args.out, "last.pt"))
        res = evaluate(model, val, args.data, device) if val else {"AP": ep}
        print(f"EPOCH {ep} val {res}", flush=True)
        if res["AP"] >= best:
            best = res["AP"]
            torch.save(sd_out, os.path.join(args.out, "best.pt"))
        json.dump({"epoch": ep, "val": res, "best": best, "arch": args.arch},
                  open(os.path.join(args.out, "status.json"), "w"))
        if (time.time() - t0) / 3600 > args.max_hours:
            break
    print("DONE best", best, flush=True)


if __name__ == "__main__":
    main()
'''
F['vitpose.py'] = r'''"""Pure-PyTorch ViTPose / ViTPose+ (classic decoder), parameter names mirror the
HuggingFace VitPoseForPoseEstimation checkpoints so their state dicts load
directly. No transformers dependency, so it runs inside the Codabench image."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class _Box(nn.Module):
    """Empty container so attribute paths match HF names."""


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.attention = _Box()
        self.attention.query = nn.Linear(dim, dim)
        self.attention.key = nn.Linear(dim, dim)
        self.attention.value = nn.Linear(dim, dim)
        self.output = _Box()
        self.output.dense = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.heads
        q = self.attention.query(x).view(b, n, h, c // h).transpose(1, 2)
        k = self.attention.key(x).view(b, n, h, c // h).transpose(1, 2)
        v = self.attention.value(x).view(b, n, h, c // h).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.output.dense(out.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, num_experts: int, part_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim - part_features)
        self.part_features = part_features
        if num_experts > 1:
            self.experts = nn.ModuleList([nn.Linear(hidden, part_features) for _ in range(num_experts)])
        else:
            self.experts = None
        self.expert_index = 0  # 0 = COCO expert in ViTPose+

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        out = self.fc2(h)
        if self.experts is not None:
            out = torch.cat([out, self.experts[self.expert_index](h)], dim=-1)
        return out


class Layer(nn.Module):
    def __init__(self, dim: int, heads: int, num_experts: int, part_features: int,
                 eps: float, drop_path: float) -> None:
        super().__init__()
        self.layernorm_before = nn.LayerNorm(dim, eps=eps)
        self.attention = Attention(dim, heads)
        self.layernorm_after = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, dim * 4, num_experts, part_features)
        self.drop_path = drop_path

    def _dp(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path == 0.0:
            return x
        keep = 1.0 - self.drop_path
        mask = x.new_empty(x.shape[0], 1, 1).bernoulli_(keep) / keep
        return x * mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._dp(self.attention(self.layernorm_before(x)))
        return x + self._dp(self.mlp(self.layernorm_after(x)))


CONFIGS = {
    # name: (dim, depth, heads, num_experts, part_features)
    "vitpose-base": (768, 12, 12, 1, 0),
    "vitpose-plus-base": (768, 12, 12, 6, 192),
    "vitpose-plus-large": (1024, 24, 16, 6, 256),
    "vitpose-plus-huge": (1280, 32, 16, 6, 320),
    # ViTPose+ with the COCO expert folded into fc2 (see densify_plus)
    "dense-base": (768, 12, 12, 1, 0),
    "dense-large": (1024, 24, 16, 1, 0),
    "dense-huge": (1280, 32, 16, 1, 0),
}


def densify_plus(state: dict, expert: int = 0) -> dict:
    """Fold ViTPose+ expert expert into fc2: cat(fc2(h), e(h)) == Linear(stacked)."""
    out = {}
    for k, v in state.items():
        if ".mlp.experts." in k:
            continue
        if k.endswith(".mlp.fc2.weight") or k.endswith(".mlp.fc2.bias"):
            prefix = k[: -len("fc2.weight")] if k.endswith("weight") else k[: -len("fc2.bias")]
            kind = "weight" if k.endswith("weight") else "bias"
            ek = f"{prefix}experts.{expert}.{kind}"
            if ek in state:
                v = torch.cat([v, state[ek]], dim=0)
        out[k] = v
    return out


class ViTPose(nn.Module):
    def __init__(self, name: str = "vitpose-plus-large", num_keypoints: int = 17,
                 eps: float = 1e-12, drop_path: float = 0.0,
                 grid: tuple[int, int] = (16, 12)) -> None:
        super().__init__()
        dim, depth, heads, experts, part = CONFIGS[name]
        self.grid = grid
        self.backbone = _Box()
        self.backbone.embeddings = _Box()
        self.backbone.embeddings.patch_embeddings = _Box()
        self.backbone.embeddings.patch_embeddings.projection = nn.Conv2d(3, dim, 16, 16, padding=2)
        self.backbone.embeddings.position_embeddings = nn.Parameter(
            torch.zeros(1, grid[0] * grid[1] + 1, dim))
        self.backbone.encoder = _Box()
        self.backbone.encoder.layer = nn.ModuleList([
            Layer(dim, heads, experts, part, eps, drop_path * i / max(depth - 1, 1))
            for i in range(depth)])
        self.backbone.layernorm = nn.LayerNorm(dim, eps=eps)
        self.head = _Box()
        self.head.deconv1 = nn.ConvTranspose2d(dim, 256, 4, 2, 1, bias=False)
        self.head.batchnorm1 = nn.BatchNorm2d(256)
        self.head.deconv2 = nn.ConvTranspose2d(256, 256, 4, 2, 1, bias=False)
        self.head.batchnorm2 = nn.BatchNorm2d(256)
        self.head.conv = nn.Conv2d(256, num_keypoints, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.backbone.embeddings
        t = emb.patch_embeddings.projection(x)
        b, c, gh, gw = t.shape
        t = t.flatten(2).transpose(1, 2)
        t = t + emb.position_embeddings[:, 1:] + emb.position_embeddings[:, :1]
        for layer in self.backbone.encoder.layer:
            t = layer(t)
        t = self.backbone.layernorm(t)
        t = t.transpose(1, 2).reshape(b, c, gh, gw)
        hd = self.head
        t = F.relu(hd.batchnorm1(hd.deconv1(t)))
        t = F.relu(hd.batchnorm2(hd.deconv2(t)))
        return hd.conv(t)
'''
F['setup.sh'] = r'''#!/bin/bash
# Colab setup: deps, starter kits, datasets, Track 3 path layout.
set -e
cd /content
pip -q install timm gdown pycocotools > /dev/null
[ -d upar12 ] || git clone -q --depth 1 https://github.com/speckean/UPAR-Challenge-2027 upar12
[ -d upar3 ] || git clone -q --depth 1 https://github.com/MickaelCormier/UPAR-Challenge-2027-Track3 upar3
if [ ! -d /content/data/PETA/images ]; then
  cd /content/upar12 && python download_datasets.py --data-dir /content/data
fi
mkdir -p /content/t3data/pa100k /content/t3data/peta
ln -sfn /content/data/Market1501 /content/t3data/market
PA=$(dirname $(find /content/data/PA100k -name '000001.jpg' | head -1))
ln -sfn "$PA" /content/t3data/pa100k/images
ln -sfn /content/data/PETA/images /content/t3data/peta/images
ls /content/data; echo "PA100k dir: $PA"; ls /content/t3data/peta/images | head -2
echo SETUP_OK
'''
for k, v in F.items():
    open('/content/code/' + k, 'w').write(v)
print(sorted(os.listdir('/content/code')))
