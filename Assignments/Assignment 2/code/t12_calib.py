"""Calibrate Track 1 thresholds and pick the Track 2 distance on the val split.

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
