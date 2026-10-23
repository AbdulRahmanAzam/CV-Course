"""UPAR metrics: Track 1 Challenge_Avg (per-dataset mean) and Track 2 mADM/mAP."""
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
