# -*- coding: utf-8 -*-
"""按配置拟合训练产物并评测。训练/打分/校准全部调用 v66 原实现,本模块只负责编排。

严格控制变量的三条实现约定:
  1. LRNP 构造前先 reseed(seed=3407),使变体 A(有伪异常)与变体 B(无伪异常)
     的初始权重逐元素相同,差异只来自扰动开关;
  2. 原型只构建一次(与 LRNP 无关),8 个配置共用;
  3. 校准按「该配置自己的打分器」重新拟合 —— 每个配置都是一个完整系统,
     而不是在 Full 的校准上再改开关。
"""
import math
import time
from contextlib import nullcontext
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from iad.model import LowRankNormalityReconstructor, AnomalyScorer, reconstruction_loss, rectangular_perturb
from iad.prototypes import build_prototypes
from iad.calibration import (fit_class_calibration, prepare_calibration,
                             apply_pixel_calibration, image_score, _base_image_score)
from iad.utils import seed_everything


class FeatureCache:
    """与 app/train.py 同名类一致,喂给 build_prototypes。"""

    def __init__(self, items: List[Dict]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _autocast(device, enabled=True):
    if device.type == "cuda" and enabled and hasattr(torch, "autocast"):
        try:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        except Exception:
            return nullcontext()
    return nullcontext()


def make_reconstructor(cfg: Dict, device):
    """构造 LRNP。调用前 reseed,保证不同变体初始权重一致。"""
    seed_everything(int(cfg["seed"]))
    m = LowRankNormalityReconstructor(
        int(cfg["feature_dim"]), 1, int(cfg["num_latents"]), int(cfg["latent_layers"]),
        int(cfg["num_heads"]), float(cfg["mlp_ratio"]), float(cfg["dropout"]),
    ).to(device)
    return m


def train_lrnp(train_z: torch.Tensor, cfg: Dict, device, tag: str = "", log=print) -> Dict:
    """复刻 app/train.py StageB 的训练循环(去掉平台日志与安全阀,数学完全一致)。"""
    model = make_reconstructor(cfg, device)
    if int(cfg["epochs"]) <= 0:
        model.eval()
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    n = train_z.shape[0]
    H, W, d = int(train_z.shape[1]), int(train_z.shape[2]), int(train_z.shape[3])
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                            weight_decay=float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=max(2, int(cfg["epochs"]) // 3))
    bs = max(1, min(int(cfg["batch_size"]), n))
    batches = max(1, n // bs)
    order = np.arange(n)
    rng = np.random.default_rng(int(cfg["seed"]))
    best_loss, best_state, nonfinite, epochs_done = float("inf"), None, 0, 0
    t0 = time.time()
    gstep = 0
    for epoch in range(1, int(cfg["epochs"]) + 1):
        rng.shuffle(order)
        ep_sum, ep_cnt = 0.0, 0
        for bi in range(batches):
            sel = order[bi * bs:(bi + 1) * bs]
            tok = train_z[torch.as_tensor(sel, dtype=torch.long)].float().to(device)
            tok = tok.reshape(len(sel), H * W, d)
            tok = F.normalize(tok, dim=-1)
            cid = torch.zeros(len(sel), device=device, dtype=torch.long)
            try:
                with _autocast(device):
                    pert = rectangular_perturb(tok, H, W, float(cfg["perturb_ratio"]),
                                               float(cfg["perturb_prob"]))
                    rec = model(pert, cid, H, W)
                    loss = reconstruction_loss(tok, rec, hard_ratio=float(cfg["hard_ratio"]))
                opt.zero_grad(set_to_none=True)
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
                    opt.step()
                    ep_sum += float(loss.item())
                    ep_cnt += 1
                else:
                    nonfinite += 1
            except Exception as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                opt.zero_grad(set_to_none=True)
                if bs > 1:
                    bs = max(1, bs // 2)
                    batches = max(1, n // bs)
                    log(f"    {tag}LRNP OOM -> batch {bs}")
                continue
            gstep += 1
            sched.step(epoch - 1 + bi / max(batches, 1))
            del tok, pert, rec, loss
        avg = ep_sum / max(ep_cnt, 1)
        if ep_cnt and math.isfinite(avg) and avg < best_loss:
            best_loss, epochs_done = avg, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        log(f"    {tag}warn: LRNP 无有效训练步(nonfinite={nonfinite}),该配置的伪异常分支视为失效")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log(f"    {tag}LRNP 训练完成 best_loss={best_loss:.5f} epochs_done={epochs_done} "
        f"steps={gstep} nonfinite={nonfinite} {time.time() - t0:.1f}s")
    return best_state


def build_scorer(cfg: Dict, device) -> AnomalyScorer:
    return AnomalyScorer(
        float(cfg["recon_weight"]), float(cfg["proto_weight"]),
        float(cfg["local_contrast_weight"]), float(cfg["gaussian_sigma"]),
        float(cfg["position_weight"]), float(cfg["position_min_reliability"]),
        tuple(cfg["multiscale_kernels"]), tuple(cfg["multiscale_weights"]),
        float(cfg["detail_weight"]), int(cfg["detail_kernel"]),
        float(cfg["peak_preserve_strength"]),
    ).to(device).eval()


@torch.inference_mode()
def score_map(z_map, model, scorer, prototypes, cfg: Dict, device, use_recon: bool):
    """z_map: [B, H, W, D](缓存的特征图原样)。返回 [B, H, W] 异常图。"""
    b, H, W, D = z_map.shape
    tok = z_map.reshape(b, H * W, D)
    cid = torch.zeros(b, device=device, dtype=torch.long)
    if use_recon:
        rec = model(tok, cid, H, W)
    else:
        rec = tok                                        # recon_weight=0 时该项不参与
    m = scorer(tok, rec, prototypes, H, W, out_hw=None)
    return m


def fit_prototypes(train_z: torch.Tensor, cfg: Dict, device, log=print) -> Dict:
    n, H, W, D = train_z.shape
    items = [{"z": train_z[i], "category_id": 0, "path": str(i)} for i in range(n)]
    cache = FeatureCache(items)
    protos = build_prototypes(cache, 1, k=int(cfg["proto_k"]),
                              sample_per_class=int(cfg["proto_sample_per_class"]),
                              tokens_per_image=int(cfg["proto_tokens_per_image"]),
                              iters=int(cfg["proto_iters"]),
                              position_grid=int(cfg["position_grid"]),
                              position_k=int(cfg["position_proto_k"]),
                              device=str(device), seed=int(cfg["seed"]),
                              progress=lambda d, t: None)
    return protos[0]


def fit_calibration(train_z, model, scorer, prototypes, cfg: Dict, device,
                    use_recon: bool, position_reliability: float, log=print) -> Dict:
    n = train_z.shape[0]
    records = {0: []}
    skipped = 0
    for i in range(n):
        z_map = train_z[i].float().unsqueeze(0).to(device)
        try:
            m = score_map(z_map, model, scorer, prototypes, cfg, device, use_recon)[0]
            records[0].append(m.float().cpu())
        except Exception as exc:
            skipped += 1
            if skipped <= 3:
                log(f"    warn: 校准第 {i} 张失败 {type(exc).__name__}: {str(exc)[:100]}")
    cal = fit_class_calibration(records, position_reliability={0: position_reliability},
                                spatial_weight=float(cfg["spatial_weight"]),
                                topk_ratio=float(cfg["topk_image_ratio"]),
                                struct_weight=float(cfg["struct_weight"]))
    if 0 not in cal:
        raise RuntimeError("校准拟合失败(该类没有可用异常图)")
    if skipped:
        log(f"    warn: 校准跳过 {skipped}/{n} 张")
    return cal[0]


@torch.inference_mode()
def evaluate_config(test_z, labels, gt, orig_hw, model, scorer, prototypes, stats,
                    cfg: Dict, device, use_recon: bool):
    """逐图算异常图 + 图像分,再交给 metrics(与原 v14_full30 完全同口径)。"""
    from abl.metrics import metrics_from_maps

    st = dict(stats)
    if not cfg.get("rcic", True):
        st.pop("image_center", None)
        st.pop("image_scale", None)
        st.pop("image_high", None)
    maps, gts, scores = [], [], []
    for i in range(test_z.shape[0]):
        z_map = test_z[i].float().unsqueeze(0).to(device)
        m = score_map(z_map, model, scorer, prototypes, cfg, device, use_recon)[0]
        m = apply_pixel_calibration(m, st)
        iscore = image_score(m.unsqueeze(0), st,
                             topk_ratio=float(cfg["topk_image_ratio"]),
                             struct_weight=float(cfg["struct_weight"]))[0]
        mm = np.nan_to_num(m.float().cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        mm = np.clip(mm, 0.0, None)
        oh, ow = orig_hw[i]
        if mm.shape != (oh, ow):
            mm = np.array(Image.fromarray(mm.astype(np.float32)).resize((ow, oh), Image.BILINEAR))
        maps.append(mm)
        scores.append(float(iscore.cpu().item()))
        gts.append(None if labels[i] == 0 else gt[i])
    # good 图贡献全 0 掩码(与原实现一致:px_gts 对 good 用 zeros)
    gts = [np.zeros(m.shape, dtype=np.uint8) if (l == 0 and g is None) else g
           for m, l, g in zip(maps, labels, gts)]
    out = metrics_from_maps(maps, gts, scores, labels)
    # 附带逐图分数,供「跨类池化」图像级指标使用(RCIC 只在池化口径上起作用)
    out["img_scores"] = [float(s) for s in scores]
    out["img_labels"] = [int(l) for l in labels]
    return out
