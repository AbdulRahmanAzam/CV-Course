"""Build + smoke-test Codabench submission zips (run in Colab).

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
