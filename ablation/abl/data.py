# -*- coding: utf-8 -*-
"""数据集发现 + 特征抽取 + 磁盘缓存。

特征只抽一次、8 个配置共用(DINOv2 前向与消融开关无关),这是整轮消融能在
几十分钟内跑完的关键。缓存内容:
    cache/<cat>/train.pt   {"z": fp16 [N,h,w,d], "paths": [...]}
    cache/<cat>/test.pt    {"z": fp16 [N,h,w,d], "paths": [...], "labels": [...],
                            "orig_hw": [...], "gt": [uint8 原尺寸掩码 或 None]}
"""
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def find_train_images(cat_dir: Path) -> List[Path]:
    """按优先级探测 OK 训练图目录(MVTec 风格与平台风格都支持)。"""
    cands = [cat_dir / "train" / "good", cat_dir / "train" / "ok",
             cat_dir / "images" / "train" / "good", cat_dir / "images" / "train",
             cat_dir / "good", cat_dir / "train"]
    for c in cands:
        if c.is_dir():
            found = sorted(p for p in c.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
            if found:
                return found
    return []


def find_test_samples(cat_dir: Path) -> List[Dict]:
    """返回 [{"img":Path, "label":0/1, "gt":Path|None}]。test/<子类>/,good 视为正常。"""
    test_root = cat_dir / "test"
    if not test_root.is_dir():
        for alt in (cat_dir / "images" / "test", cat_dir / "test"):
            if alt.is_dir():
                test_root = alt
                break
    gt_root = cat_dir / "ground_truth"
    out: List[Dict] = []
    for sub in sorted(os.listdir(test_root)):
        subdir = test_root / sub
        if not subdir.is_dir():
            continue
        is_good = sub.lower() in ("good", "ok")
        for fn in sorted(os.listdir(subdir)):
            if not fn.lower().endswith(IMG_EXTS):
                continue
            img = subdir / fn
            gt = None
            if not is_good:
                for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
                    stem = os.path.splitext(fn)[0]
                    cand = gt_root / sub / (stem + ext)
                    if cand.is_file():
                        gt = cand
                        break
            out.append({"img": img, "label": 0 if is_good else 1, "gt": gt})
    return out


def orig_size(path: Path) -> Tuple[int, int]:
    """只读文件头拿 (h, w),不解码像素。"""
    with Image.open(path) as im:
        return im.size[1], im.size[0]


@torch.inference_mode()
def _to_tensor(path: Path, size: int, resample: str) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    mode = Image.BILINEAR if resample == "bilinear" else Image.BICUBIC
    im = im.resize((size, size), mode)
    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy((arr - MEAN) / STD)


@torch.inference_mode()
def extract_z(paths: List[Path], backbone, projector, size: int, device,
              resample: str = "bilinear", batch: int = 8, log=print) -> torch.Tensor:
    """抽 token 特征图 z: [N, h, w, d] fp16 (CPU)。"""
    zs = []
    t0 = time.time()
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        x = torch.stack([_to_tensor(p, size, resample) for p in chunk]).to(device)
        z = projector(backbone(x))                    # [B,h,w,d]
        zs.append(z.cpu().half())
        if log and (i // batch) % 10 == 0:
            el = time.time() - t0
            log(f"    features {min(i + batch, len(paths))}/{len(paths)} "
                f"({el / max(i + 1, 1):.3f}s/img)")
    return torch.cat(zs, dim=0)


def load_gt_mask(gt: Optional[Path], orig_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if gt is None:
        return None
    g = np.array(Image.open(gt).convert("L"))
    g = (g > 127).astype(np.uint8)
    if g.shape != orig_hw:
        g = np.array(Image.fromarray(g).resize((orig_hw[1], orig_hw[0]), Image.NEAREST))
    return g


def prepare_class(cat: str, dataset_root: Path, cache_dir: Path, backbone, projector,
                  cfg: Dict, device, resample: str = "bilinear", use_cache: bool = True,
                  max_train: int = 0, max_test: int = 0, log=print) -> Dict:
    """返回 {"train_z":Tensor, "test_z":Tensor, "labels":[], "gt":[], "orig_hw":[]}"""
    cat_dir = Path(dataset_root) / cat
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tp = cache_dir / f"{cat}.pt"
    if use_cache and tp.is_file():
        blob = torch.load(tp, map_location="cpu")
        blob["gt"] = [load_gt_mask(Path(p) if p else None, tuple(hw))
                      for p, hw in zip(blob.get("gt_paths", [""] * len(blob["labels"])),
                                       blob["orig_hw"])]
        log(f"  [{cat}] 特征缓存命中 {tp.name} "
            f"(train={blob['train_z'].shape[0]}, test={blob['test_z'].shape[0]})")
        return blob

    train_paths = find_train_images(cat_dir)
    samples = find_test_samples(cat_dir)
    if not train_paths:
        raise RuntimeError(f"{cat_dir} 下没找到 OK 训练图(train/good 等) ")
    if not samples:
        raise RuntimeError(f"{cat_dir} 下没找到 test 图")
    if max_train > 0:
        train_paths = train_paths[:max_train]
    if max_test > 0:
        samples = samples[:max_test]
    log(f"  [{cat}] train(good)={len(train_paths)}  test={len(samples)} "
        f"(缺陷 {sum(1 for s in samples if s['label'] == 1)})")

    size = int(cfg["image_size"])
    train_z = extract_z(train_paths, backbone, projector, size, device, resample,
                        log=log if False else lambda *a: None)
    test_z = extract_z([s["img"] for s in samples], backbone, projector, size, device,
                       resample, log=lambda *a: None)
    orig_hw = [orig_size(s["img"]) for s in samples]
    gt = [load_gt_mask(s["gt"], hw) for s, hw in zip(samples, orig_hw)]
    blob = {"train_z": train_z, "train_paths": [str(p) for p in train_paths],
            "test_z": test_z, "test_paths": [str(s["img"]) for s in samples],
            "labels": [int(s["label"]) for s in samples],
            "orig_hw": [list(hw) for hw in orig_hw], "gt": gt,
            "gt_paths": [str(s["gt"]) if s["gt"] is not None else "" for s in samples]}
    # GT 掩码不落盘(服务器 /data 已接近写满),每次从 png 现读,1300 张约几秒
    slim = {k: v for k, v in blob.items() if k != "gt"}
    torch.save(slim, tp)
    log(f"  [{cat}] 特征已缓存 -> {tp}")
    return blob
