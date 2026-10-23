"""Fine-tune CLIP ViT on UPAR attributes (Track 1, reused for Track 2).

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
    ap.add_argument("--grad_ckpt", action="store_true")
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
    model.grad_ckpt = args.grad_ckpt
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
