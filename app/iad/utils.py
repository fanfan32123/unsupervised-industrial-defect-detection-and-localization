from __future__ import annotations
import json
import math
import os
import random
from pathlib import Path
from typing import Iterable, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed: int = 3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump_json(obj, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sincos_2d(h: int, w: int, dim: int, device=None, dtype=None) -> torch.Tensor:
    """2D sine/cos positional encoding, shape [h*w, dim]."""
    if dim % 4 != 0:
        raise ValueError("feature_dim must be divisible by 4 for 2D sin/cos positional encoding")
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32), indexing="ij"
    )
    omega = torch.arange(dim // 4, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / max(1, dim // 4 - 1)))
    out_x = x.reshape(-1, 1) * omega.reshape(1, -1)
    out_y = y.reshape(-1, 1) * omega.reshape(1, -1)
    pos = torch.cat([out_x.sin(), out_x.cos(), out_y.sin(), out_y.cos()], dim=1)
    if dtype is not None:
        pos = pos.to(dtype=dtype)
    return pos


def gaussian_blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = max(1, int(round(3 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel1 = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    kernel1 = kernel1 / kernel1.sum()
    kx = kernel1.view(1, 1, 1, -1)
    ky = kernel1.view(1, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kx)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, ky)


def robust_scale(x: torch.Tensor, center: float, high: float, eps: float = 1e-6) -> torch.Tensor:
    return (x - center) / max(float(high - center), eps)
