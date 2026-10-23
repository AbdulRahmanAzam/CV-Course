"""Pure-PyTorch ViTPose / ViTPose+ (classic decoder), parameter names mirror the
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
