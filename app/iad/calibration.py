from __future__ import annotations
from typing import Dict, List, Optional
import torch


def map_descriptor(x: torch.Tensor, topk_ratio: float = 0.01) -> torch.Tensor:
    # x [B,H,W]; always compute statistics in fp32 because torch.quantile rejects fp16/bf16.
    f = x.float().flatten(1)
    k1 = max(1, int(f.shape[1] * topk_ratio))
    k5 = max(1, int(f.shape[1] * 0.05))
    q95 = torch.quantile(f, 0.95, dim=1)
    q99 = torch.quantile(f, 0.99, dim=1)
    return torch.stack([
        f.mean(dim=1), f.std(dim=1), q95, q99, f.max(dim=1).values,
        torch.topk(f, k1, dim=1).values.mean(dim=1),
        torch.topk(f, k5, dim=1).values.mean(dim=1),
    ], dim=1)


def _base_image_score(score: torch.Tensor, stats: Dict, topk_ratio: float, struct_weight: float) -> torch.Tensor:
    score32 = score.float()
    f = score32.flatten(1)
    k = max(1, int(f.shape[1] * topk_ratio))
    top = torch.topk(f, k, dim=1).values.mean(dim=1)
    desc = map_descriptor(score32, topk_ratio=topk_ratio)
    mean = torch.as_tensor(stats["desc_mean"], device=score.device, dtype=torch.float32)
    std = torch.as_tensor(stats["desc_std"], device=score.device, dtype=torch.float32).clamp_min(1e-6)
    z = ((desc - mean) / std).clamp(-8, 20)
    struct = torch.sqrt((z ** 2).mean(dim=1))
    return top + struct_weight * struct


def fit_class_calibration(records: Dict[int, List[torch.Tensor]],
                          position_reliability: Optional[Dict[int, float]] = None,
                          spatial_weight: float = 0.60,
                          spatial_min_samples: int = 8,
                          topk_ratio: float = 0.01,
                          struct_weight: float = 0.25) -> Dict[int, Dict]:
    """Fit all calibration using only train/good anomaly maps.

    v2 adds:
      * SRPC: spatial robust pixel calibration with sample-count/reliability shrinkage;
      * RCIC: robust class-normalized image calibration so scores from 30 products share a scale.
    """
    out: Dict[int, Dict] = {}
    position_reliability = position_reliability or {}
    for cid, maps in records.items():
        if not maps:
            continue
        maps_f = [m.float() for m in maps]
        x = torch.cat([m.flatten() for m in maps_f]).float()
        center = float(torch.quantile(x, 0.50))
        high = float(torch.quantile(x, 0.995))
        global_scale = max(high - center, 1e-6)

        stats: Dict = {
            "pixel_center": center,
            "pixel_high": high,
            "num_calibration_images": len(maps_f),
        }

        # SRPC. With very few train-good images, alpha naturally shrinks toward zero.
        same_shape = len({tuple(m.shape) for m in maps_f}) == 1
        reliability = float(position_reliability.get(cid, 0.0))
        n = len(maps_f)
        if same_shape and n >= int(spatial_min_samples) and spatial_weight > 0:
            stack = torch.stack(maps_f, dim=0)  # [N,H,W]
            sp_center = torch.quantile(stack, 0.50, dim=0)
            sp_high = torch.quantile(stack, 0.99, dim=0)
            # Avoid pathological tiny local scales by shrinking toward the global scale.
            sp_scale = (sp_high - sp_center).clamp_min(global_scale * 0.25)
            sample_factor = n / (n + 20.0)
            alpha = float(max(0.0, min(0.85, spatial_weight * max(reliability, 0.15) * sample_factor)))
            stats.update({
                "spatial_center": sp_center.tolist(),
                "spatial_scale": sp_scale.tolist(),
                "spatial_alpha": alpha,
            })
        else:
            stats["spatial_alpha"] = 0.0

        norm_maps = [apply_pixel_calibration(m, stats) for m in maps_f]
        desc = torch.cat([map_descriptor(m.unsqueeze(0), topk_ratio=topk_ratio) for m in norm_maps], dim=0).float()
        dmean = desc.mean(dim=0)
        dstd = desc.std(dim=0, unbiased=False).clamp_min(1e-6)
        stats["desc_mean"] = dmean.tolist()
        stats["desc_std"] = dstd.tolist()

        # RCIC: fit the distribution of the actual image score on train-good only.
        raw = torch.cat([
            _base_image_score(m.unsqueeze(0), stats, topk_ratio=topk_ratio, struct_weight=struct_weight)
            for m in norm_maps
        ]).float()
        im_center = torch.quantile(raw, 0.50)
        im_high = torch.quantile(raw, 0.99)
        mad = torch.quantile(torch.abs(raw - im_center), 0.50)
        # q99-center is robust for tails; MAD protects small-n/flat cases.
        im_scale = torch.maximum(im_high - im_center, 3.0 * 1.4826 * mad).clamp_min(1e-4)
        stats.update({
            "image_center": float(im_center),
            "image_scale": float(im_scale),
            "image_high": float(im_high),
        })
        out[cid] = stats
    return out


def prepare_calibration(calibration: Dict, device: torch.device) -> Dict[int, Dict]:
    """Move optional spatial calibration maps once to the inference device."""
    out: Dict[int, Dict] = {}
    for k, v in calibration.items():
        st = dict(v)
        if "spatial_center" in st and not torch.is_tensor(st["spatial_center"]):
            st["spatial_center"] = torch.as_tensor(st["spatial_center"], device=device, dtype=torch.float32)
        elif torch.is_tensor(st.get("spatial_center")):
            st["spatial_center"] = st["spatial_center"].to(device=device, dtype=torch.float32)
        if "spatial_scale" in st and not torch.is_tensor(st["spatial_scale"]):
            st["spatial_scale"] = torch.as_tensor(st["spatial_scale"], device=device, dtype=torch.float32)
        elif torch.is_tensor(st.get("spatial_scale")):
            st["spatial_scale"] = st["spatial_scale"].to(device=device, dtype=torch.float32)
        out[int(k)] = st
    return out


def apply_pixel_calibration(score: torch.Tensor, stats: Dict) -> torch.Tensor:
    score32 = score.float()
    center = float(stats["pixel_center"])
    high = float(stats["pixel_high"])
    global_norm = ((score32 - center) / max(high - center, 1e-6)).clamp_min(0)

    alpha = float(stats.get("spatial_alpha", 0.0))
    sp_center = stats.get("spatial_center")
    sp_scale = stats.get("spatial_scale")
    if alpha > 0 and sp_center is not None and sp_scale is not None:
        sp_center = torch.as_tensor(sp_center, device=score.device, dtype=torch.float32)
        sp_scale = torch.as_tensor(sp_scale, device=score.device, dtype=torch.float32).clamp_min(1e-6)
        if tuple(sp_center.shape) == tuple(score32.shape[-2:]):
            local_norm = ((score32 - sp_center) / sp_scale).clamp_min(0)
            return (1.0 - alpha) * global_norm + alpha * local_norm
    return global_norm


def image_score(score: torch.Tensor, stats: Dict, topk_ratio: float = 0.01, struct_weight: float = 0.25) -> torch.Tensor:
    """Return a class-normalized image anomaly score.

    Old checkpoints without RCIC fields remain supported and return the legacy raw score.
    """
    raw = _base_image_score(score, stats, topk_ratio=topk_ratio, struct_weight=struct_weight)
    if "image_center" not in stats or "image_scale" not in stats:
        return raw
    center = float(stats["image_center"])
    scale = max(float(stats["image_scale"]), 1e-6)
    return ((raw - center) / scale).clamp(min=-2.0, max=30.0)
