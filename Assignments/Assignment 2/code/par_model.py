"""CLIP ViT (timm parameter names) + attribute head, pure PyTorch.

Weights are initialised from timm vit_base_patch16_clip_224.openai during
training; at inference only torch is needed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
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
    "clip-l14-gelu": (1024, 24, 16, 14, False),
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
        self.grad_ckpt = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(t.shape[0], -1, -1), t], 1) + self.pos_embed
        t = self.norm_pre(t)
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                t = torch.utils.checkpoint.checkpoint(blk, t, use_reentrant=False)
            else:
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
