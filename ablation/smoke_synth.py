# -*- coding: utf-8 -*-
"""生成本地冒烟用的合成数据集(MVTec 风格目录),用于在没有真实数据时验证整条消融链路。

    python smoke_synth.py --out ./_smoke_dataset
目录结构:
    <out>/<cat>/train/good/*.png
    <out>/<cat>/test/good/*.png
    <out>/<cat>/test/scratch/*.png
    <out>/<cat>/ground_truth/scratch/*.png
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def make_img(rng, size, defect=False):
    base = np.zeros((size, size, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    base[..., 0] = 0.5 + 0.25 * np.sin(xx / 7.0)                    # 周期纹理
    base[..., 1] = 0.5 + 0.25 * np.cos(yy / 9.0)
    base[..., 2] = 0.6 + 0.10 * ((xx // 16 + yy // 16) % 2)          # 方块栅格
    base += rng.normal(0, 0.02, base.shape)
    mask = np.zeros((size, size), dtype=np.uint8)
    if defect:
        y0 = int(rng.integers(10, size - 40)); x0 = int(rng.integers(10, size - 40))
        h, w = int(rng.integers(12, 30)), int(rng.integers(4, 10))
        base[y0:y0 + h, x0:x0 + w] = 0.95 + rng.normal(0, 0.05, (h, w, 3))
        mask[y0:y0 + h, x0:x0 + w] = 255
    img = np.clip(base * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(img), Image.fromarray(mask)


def build(out: Path, n_train=8, n_good=4, n_defect=4, size=192):
    rng = np.random.default_rng(3407)
    for cat in ("synthA", "synthB"):
        for part in ("train/good", "test/good", "test/scratch", "ground_truth/scratch"):
            (out / cat / part).mkdir(parents=True, exist_ok=True)
        for i in range(n_train):
            im, _ = make_img(rng, size, False)
            im.save(out / cat / "train/good" / f"{i:03d}.png")
        for i in range(n_good):
            im, _ = make_img(rng, size, False)
            im.save(out / cat / "test/good" / f"{i:03d}.png")
        for i in range(n_defect):
            im, mk = make_img(rng, size, True)
            im.save(out / cat / "test/scratch" / f"{i:03d}.png")
            mk.save(out / cat / "ground_truth/scratch" / f"{i:03d}.png")
    print(f"synthetic dataset written -> {out}  (2 类, 每类 train={n_train} "
          f"test={n_good + n_defect})")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=str(Path(__file__).resolve().parent / "_smoke_dataset"))
    args = a.parse_args()
    build(Path(args.out))
