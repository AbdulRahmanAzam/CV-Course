"""Fine-tune ViTPose(+) on UPAR-Pose (PoseTrack18 17-slot layout).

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
