from __future__ import annotations
from typing import Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import sincos_2d, gaussian_blur2d


class FeedForward(nn.Module):
    def __init__(self, dim: int, ratio: float, dropout: float):
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class LatentBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, mlp_ratio, dropout)

    def forward(self, x):
        q = self.n1(x)
        x = x + self.attn(q, q, q, need_weights=False)[0]
        x = x + self.ffn(self.n2(x))
        return x


class LowRankNormalityReconstructor(nn.Module):
    """Perceiver-like low-rank Transformer normality bottleneck."""
    def __init__(self, dim: int, num_classes: int, num_latents: int = 64,
                 latent_layers: int = 2, heads: int = 8, mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_classes = num_classes
        self.num_latents = num_latents
        self.latents = nn.Parameter(torch.randn(num_latents, dim) * 0.02)
        self.class_embed = nn.Embedding(num_classes + 1, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.lat_norm = nn.LayerNorm(dim)
        self.cross_in = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.latent_blocks = nn.ModuleList([
            LatentBlock(dim, heads, mlp_ratio, dropout) for _ in range(latent_layers)
        ])
        self.query_norm = nn.LayerNorm(dim)
        self.cross_out = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.out_norm = nn.LayerNorm(dim)
        self.out_ffn = FeedForward(dim, mlp_ratio, dropout)
        self.out = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, class_ids: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, d = tokens.shape
        if n != h * w:
            raise ValueError(f"Token count {n} != {h}x{w}")
        cls = self.class_embed(class_ids.clamp(0, self.num_classes)).unsqueeze(1)
        lat = self.latents.unsqueeze(0).expand(b, -1, -1) + cls
        inp = self.in_norm(tokens)
        lat = lat + self.cross_in(self.lat_norm(lat), inp, inp, need_weights=False)[0]
        for block in self.latent_blocks:
            lat = block(lat)
        pos = sincos_2d(h, w, d, device=tokens.device, dtype=tokens.dtype).unsqueeze(0).expand(b, -1, -1)
        query = pos + cls
        rec = self.cross_out(self.query_norm(query), lat, lat, need_weights=False)[0]
        rec = rec + self.out_ffn(self.out_norm(rec))
        return F.normalize(self.out(rec), dim=-1)


def rectangular_perturb(tokens: torch.Tensor, h: int, w: int, ratio: float, prob: float) -> torch.Tensor:
    if prob <= 0 or ratio <= 0:
        return tokens
    b, n, d = tokens.shape
    x = tokens.clone().view(b, h, w, d)
    for i in range(b):
        if torch.rand((), device=x.device) > prob:
            continue
        area = max(1, int(h * w * ratio))
        rh = max(1, int(round(math.sqrt(area))))
        rw = max(1, int(math.ceil(area / rh)))
        rh, rw = min(rh, h), min(rw, w)
        y0 = int(torch.randint(0, max(1, h - rh + 1), (1,), device=x.device))
        x0 = int(torch.randint(0, max(1, w - rw + 1), (1,), device=x.device))
        src = (i + int(torch.randint(1, max(2, b), (1,), device=x.device))) % b if b > 1 else i
        patch = x[src, y0:y0+rh, x0:x0+rw].detach()
        noise = torch.randn_like(patch) * 0.05
        x[i, y0:y0+rh, x0:x0+rw] = F.normalize(patch + noise, dim=-1)
    return x.view(b, n, d)


def reconstruction_loss(target: torch.Tensor, pred: torch.Tensor, hard_ratio: float = 0.7) -> torch.Tensor:
    cos = 1.0 - F.cosine_similarity(target, pred, dim=-1)
    l1 = F.smooth_l1_loss(pred, target, reduction="none").mean(dim=-1)
    loss_map = cos + 0.5 * l1
    if 0 < hard_ratio < 1:
        k = max(1, int(loss_map.shape[1] * hard_ratio))
        loss_map = torch.topk(loss_map, k=k, dim=1, largest=True).values
    return loss_map.mean()


def _safe_avg_pool2d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Average pooling with non-zero boundary padding to avoid suppressing edge defects."""
    k = int(kernel_size)
    if k <= 1:
        return x
    if k % 2 == 0:
        k += 1
    p = k // 2
    # reflect requires pad < spatial size; otherwise replicate is safe.
    mode = "reflect" if x.shape[-2] > p and x.shape[-1] > p else "replicate"
    return F.avg_pool2d(F.pad(x, (p, p, p, p), mode=mode), kernel_size=k, stride=1, padding=0)


def local_contrast(score: torch.Tensor, weight: float, kernel: int = 5) -> torch.Tensor:
    if weight <= 0:
        return score
    x = score.unsqueeze(1)
    local = _safe_avg_pool2d(x, kernel)
    return (x + weight * F.relu(x - local)).squeeze(1)


class AnomalyScorer(nn.Module):
    """Pixel-first scorer.

    v2 changes over the original scorer:
      1) boundary-safe pooling (reflect/replicate, never zero padding),
      2) DCR: detail-consistency residual between observed and reconstructed local high-frequency features,
      3) PPMF: peak-preserving multi-scale fusion, which restores fine peaks instead of averaging them away.
    """
    def __init__(self, recon_weight: float = 0.7, proto_weight: float = 0.3,
                 local_contrast_weight: float = 0.1, gaussian_sigma: float = 0.5,
                 position_weight: float = 0.25, position_min_reliability: float = 0.05,
                 multiscale_kernels=(1, 3, 5), multiscale_weights=(0.78, 0.17, 0.05),
                 detail_weight: float = 0.18, detail_kernel: int = 3,
                 peak_preserve_strength: float = 0.75):
        super().__init__()
        total = max(recon_weight + proto_weight, 1e-6)
        self.recon_weight = recon_weight / total
        self.proto_weight = proto_weight / total
        self.local_contrast_weight = float(local_contrast_weight)
        self.gaussian_sigma = float(gaussian_sigma)
        self.position_weight = float(position_weight)
        self.position_min_reliability = float(position_min_reliability)
        self.multiscale_kernels = tuple(int(k) for k in multiscale_kernels)
        self.multiscale_weights = tuple(float(w) for w in multiscale_weights)
        self.detail_weight = float(detail_weight)
        self.detail_kernel = int(detail_kernel)
        self.peak_preserve_strength = float(peak_preserve_strength)
        if len(self.multiscale_kernels) != len(self.multiscale_weights):
            raise ValueError("multiscale_kernels and multiscale_weights must have equal length")

    @staticmethod
    def _distance_to_centers(tokens: torch.Tensor, centers: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        # prototypes 在 build_prototypes 里是 .cpu() 保存的，而 tokens 在训练/推理的
        # device（如 cuda）上。若不搬到同设备，`flat @ prot.T` 会报
        # "cuda:0 and cpu" 设备不匹配（训练端 calibration 因此 124/124 全部跳过）。
        centers = centers.to(tokens.device)
        prot = F.normalize(centers.float(), dim=-1)
        outs = []
        flat = F.normalize(tokens.float().reshape(-1, tokens.shape[-1]), dim=-1)
        for s in range(0, flat.shape[0], chunk):
            sim = flat[s:s+chunk] @ prot.T
            outs.append(1.0 - sim.max(dim=1).values)
        return torch.cat(outs).reshape(tokens.shape[0], tokens.shape[1])

    def prototype_distance(self, tokens: torch.Tensor, prototype_pack, h: int, w: int) -> torch.Tensor:
        if torch.is_tensor(prototype_pack):
            return self._distance_to_centers(tokens, prototype_pack)
        global_proto = prototype_pack["global"]
        global_dist = self._distance_to_centers(tokens, global_proto)
        pos_dict = prototype_pack.get("position", {})
        reliability = float(prototype_pack.get("position_reliability", 0.0))
        if not pos_dict or reliability < self.position_min_reliability or self.position_weight <= 0:
            return global_dist
        from .prototypes import position_region_ids
        grid = int(prototype_pack.get("position_grid", 1))
        rids = position_region_ids(h, w, grid, device=tokens.device)
        pos_dist = global_dist.clone()
        for rid_raw, centers in pos_dict.items():
            rid = int(rid_raw)
            mask = (rids == rid)
            if torch.any(mask):
                pos_dist[:, mask] = self._distance_to_centers(tokens[:, mask, :], centers)
        alpha = min(max(self.position_weight * reliability, 0.0), 0.85)
        return (1.0 - alpha) * global_dist + alpha * pos_dist

    def detail_consistency(self, tokens: torch.Tensor, rec: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Compare local high-frequency DINO structure of input vs reconstructed normality.

        This branch has no trainable parameters and is intentionally lightweight. It is useful for
        thin scratches, dots, burrs and edge damage that can be diluted on a 32x32 token map.
        """
        if self.detail_weight <= 0:
            return torch.zeros((tokens.shape[0], h, w), device=tokens.device, dtype=torch.float32)
        t = F.normalize(tokens.float(), dim=-1).view(tokens.shape[0], h, w, -1).permute(0, 3, 1, 2)
        r = F.normalize(rec.float(), dim=-1).view(rec.shape[0], h, w, -1).permute(0, 3, 1, 2)
        t_hi = t - _safe_avg_pool2d(t, self.detail_kernel)
        r_hi = r - _safe_avg_pool2d(r, self.detail_kernel)
        # RMS detail mismatch; normal-only calibration later removes category-specific baseline noise.
        return torch.sqrt(torch.mean((t_hi - r_hi) ** 2, dim=1).clamp_min(1e-12))

    def _multiscale_fuse(self, score: torch.Tensor) -> torch.Tensor:
        if len(self.multiscale_kernels) <= 1:
            return score
        x = score.unsqueeze(1)
        acc = torch.zeros_like(x)
        denom = 0.0
        for k, weight in zip(self.multiscale_kernels, self.multiscale_weights):
            if weight <= 0:
                continue
            y = x if k <= 1 else _safe_avg_pool2d(x, k)
            acc = acc + weight * y
            denom += weight
        fused = acc / max(denom, 1e-6)
        # PPMF: preserve local peaks that would otherwise be washed out by medium/coarse averaging.
        if self.peak_preserve_strength > 0:
            fused = fused + self.peak_preserve_strength * F.relu(x - fused)
        return fused.squeeze(1)

    def forward(self, tokens: torch.Tensor, rec: torch.Tensor, prototypes,
                h: int, w: int, out_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        r = 1.0 - F.cosine_similarity(tokens.float(), rec.float(), dim=-1)
        p = self.prototype_distance(tokens, prototypes, h, w)
        s = self.recon_weight * r + self.proto_weight * p
        s = s.view(tokens.shape[0], h, w)
        if self.detail_weight > 0:
            s = s + self.detail_weight * self.detail_consistency(tokens, rec, h, w)
        s = self._multiscale_fuse(s)
        s = local_contrast(s, self.local_contrast_weight)
        if out_hw is not None:
            s = F.interpolate(s.unsqueeze(1), size=out_hw, mode="bicubic", align_corners=False)
            s = gaussian_blur2d(s, self.gaussian_sigma).squeeze(1)
        return s
