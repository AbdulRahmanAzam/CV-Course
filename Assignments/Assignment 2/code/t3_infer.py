"""Track 3 inference helpers: box warp, flip TTA, DARK decoding.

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
