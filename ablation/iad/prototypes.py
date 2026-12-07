from __future__ import annotations
from typing import Callable, Dict, List, Any, Optional
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def torch_kmeans(x: torch.Tensor, k: int, iters: int = 12, seed: int = 3407) -> torch.Tensor:
    x = F.normalize(x.float(), dim=1)
    n = x.shape[0]
    k = max(1, min(k, n))
    g = torch.Generator(device=x.device).manual_seed(seed)
    idx = torch.randperm(n, generator=g, device=x.device)[:k]
    centers = x[idx].clone()
    for _ in range(iters):
        sim = x @ centers.T
        labels = sim.argmax(dim=1)
        new = torch.zeros_like(centers)
        counts = torch.zeros(k, device=x.device)
        new.index_add_(0, labels, x)
        counts.index_add_(0, labels, torch.ones(n, device=x.device))
        empty = counts == 0
        new = new / counts.clamp_min(1).unsqueeze(1)
        if empty.any():
            nearest = sim.max(dim=1).values
            far = torch.topk(-nearest, k=int(empty.sum()), largest=True).indices
            new[empty] = x[far]
        centers = F.normalize(new, dim=1)
    return centers


def _trim_chunks(chunks: List[np.ndarray], cap: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Keep bounded memory while streaming normal patch tokens."""
    total = sum(int(x.shape[0]) for x in chunks)
    if total <= max(cap * 2, cap + 1024):
        return chunks
    x = np.concatenate(chunks, axis=0)
    if x.shape[0] > cap:
        idx = rng.choice(x.shape[0], cap, replace=False)
        x = x[idx]
    return [x.astype(np.float16, copy=False)]


def _region_ids(h: int, w: int, grid: int) -> np.ndarray:
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]
    gy = np.minimum((yy * grid) // max(h, 1), grid - 1)
    gx = np.minimum((xx * grid) // max(w, 1), grid - 1)
    rid = gy * grid + gx
    return np.broadcast_to(rid, (h, w)).reshape(-1)


def position_region_ids(h: int, w: int, grid: int, device=None) -> torch.Tensor:
    yy = torch.arange(h, device=device).view(h, 1)
    xx = torch.arange(w, device=device).view(1, w)
    gy = torch.clamp((yy * grid) // max(h, 1), max=grid - 1)
    gx = torch.clamp((xx * grid) // max(w, 1), max=grid - 1)
    return (gy * grid + gx).expand(h, w).reshape(-1)


def _normalize_np(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def _position_reliability(region_arrays: Dict[int, np.ndarray]) -> float:
    """Estimate whether spatial routing is useful using only normal features.

    Structured products usually have different normal feature distributions at different positions;
    translation-invariant textures do not.  Reliability is high only when inter-region separation is
    large compared with within-region spread.
    """
    if len(region_arrays) < 2:
        return 0.0
    means = []
    within = []
    concentration = []
    for x in region_arrays.values():
        if x.size == 0:
            continue
        xf = _normalize_np(x.astype(np.float32, copy=False))
        raw_mean = xf.mean(axis=0)
        concentration.append(float(np.linalg.norm(raw_mean)))
        m = _normalize_np(raw_mean[None])[0]
        means.append(m)
        sample = xf if xf.shape[0] <= 2048 else xf[np.linspace(0, xf.shape[0]-1, 2048, dtype=np.int64)]
        within.append(float(np.mean(1.0 - sample @ m)))
    if len(means) < 2:
        return 0.0
    m = np.stack(means, axis=0)
    sim = np.clip(m @ m.T, -1.0, 1.0)
    iu = np.triu_indices(sim.shape[0], k=1)
    between = float(np.mean(1.0 - sim[iu])) if len(iu[0]) else 0.0
    within_mean = float(np.mean(within)) if within else 0.0
    coherence = float(np.mean(concentration)) if concentration else 0.0
    # Random/high-entropy regions can have arbitrary mean directions. Multiplying by concentration
    # suppresses that failure mode; coherent but translation-invariant textures still have low between.
    rel = between / max(between + within_mean, 1e-8)
    rel *= np.clip(coherence / 0.30, 0.0, 1.0)
    rel = np.clip((rel - 0.10) / 0.50, 0.0, 1.0)
    return float(rel)


@torch.inference_mode()
def build_prototypes(
    cache_dataset,
    num_classes: int,
    k: int = 48,
    sample_per_class: int = 30000,
    tokens_per_image: int = 768,
    iters: int = 12,
    position_grid: int = 3,
    position_k: int = 12,
    device: str = "cuda",
    seed: int = 3407,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Build global + PAPR normal prototypes with bounded host memory.

    Classes are processed one at a time, so RAM usage does not grow with the number of product
    categories. Only train/good cached features are touched.

    progress: 可选回调 progress(done_classes, total_classes)，让调用方把进度写进
    state.txt（否则这一段在平台上是一段没有任何输出的"假死"期）。
    """
    rng = np.random.default_rng(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    region_cap = max(1500, int(sample_per_class / max(position_grid * position_grid, 1)))

    def _tick(done: int) -> None:
        if progress is None:
            return
        try:
            progress(done, num_classes)
        except Exception:
            pass

    # Build lightweight class -> dataset-index mapping without loading feature arrays.
    class_indices: Dict[int, List[int]] = {i: [] for i in range(num_classes)}
    if hasattr(cache_dataset, "items"):
        for i, meta in enumerate(cache_dataset.items):
            class_indices[int(meta["category_id"])].append(i)
    else:
        # Generic fallback. FeatureCacheDataset takes the fast path above.
        for i in range(len(cache_dataset)):
            class_indices[int(cache_dataset[i]["category_id"])].append(i)

    out: Dict[int, Dict[str, Any]] = {}
    for cid in tqdm(range(num_classes), desc="build class normal prototypes"):
        _tick(cid)
        indices = class_indices.get(cid, [])
        if not indices:
            continue
        global_chunks: List[np.ndarray] = []
        region_chunks: Dict[int, List[np.ndarray]] = {
            r: [] for r in range(position_grid * position_grid)
        }

        for ds_idx in indices:
            item = cache_dataset[ds_idx]
            zt = item["z"]
            h, w, d = int(zt.shape[0]), int(zt.shape[1]), int(zt.shape[2])
            z = zt.reshape(-1, d).numpy().astype(np.float16, copy=False)
            rids = _region_ids(h, w, position_grid)

            if z.shape[0] > tokens_per_image:
                sel = rng.choice(z.shape[0], tokens_per_image, replace=False)
                zg = z[sel]
            else:
                zg = z
            global_chunks.append(zg)
            global_chunks = _trim_chunks(global_chunks, sample_per_class, rng)

            per_region_budget = max(32, tokens_per_image // max(position_grid * position_grid, 1))
            for rid in range(position_grid * position_grid):
                idx = np.flatnonzero(rids == rid)
                if idx.size == 0:
                    continue
                if idx.size > per_region_budget:
                    idx = rng.choice(idx, per_region_budget, replace=False)
                region_chunks[rid].append(z[idx])
                region_chunks[rid] = _trim_chunks(region_chunks[rid], region_cap, rng)

        gx = np.concatenate(global_chunks, axis=0)
        if gx.shape[0] > sample_per_class:
            gx = gx[rng.choice(gx.shape[0], sample_per_class, replace=False)]
        global_proto = torch_kmeans(
            torch.from_numpy(gx.astype(np.float32, copy=False)).to(dev),
            k=k, iters=iters, seed=seed + cid,
        ).cpu()

        pos_proto: Dict[int, torch.Tensor] = {}
        region_arrays: Dict[int, np.ndarray] = {}
        for rid, chunks in region_chunks.items():
            if not chunks:
                continue
            rx = np.concatenate(chunks, axis=0)
            if rx.shape[0] > region_cap:
                rx = rx[rng.choice(rx.shape[0], region_cap, replace=False)]
            region_arrays[rid] = rx
            pos_proto[rid] = torch_kmeans(
                torch.from_numpy(rx.astype(np.float32, copy=False)).to(dev),
                k=position_k, iters=max(6, iters // 2), seed=seed + cid * 97 + rid,
            ).cpu()

        out[cid] = {
            "global": global_proto,
            "position": pos_proto,
            "position_grid": int(position_grid),
            "position_reliability": _position_reliability(region_arrays),
        }
        _tick(cid + 1)
    return out
