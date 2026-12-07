# -*- coding: utf-8 -*-
"""合并并行分片结果,打印最终两张汇总表(宏平均 + 跨类池化)。

用法: python merge_ablation.py --out ./results
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from abl.configs import CONFIGS, METRIC_ORDER, METRIC_LABEL          # noqa: E402
from abl.metrics import _ap, _max_f1                                  # noqa: E402

BAR = "=" * 108


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=str(HERE / "results"))
    a.add_argument("--pattern", default="ablation_results_part*.json")
    args = a.parse_args()
    files = sorted(glob.glob(os.path.join(args.out, args.pattern)))
    if not files:
        files = sorted(glob.glob(os.path.join(args.out, "ablation_results*.json")))
    if not files:
        print(f"[FATAL] {args.out} 下没有结果文件", flush=True)
        return 1
    print(BAR, flush=True)
    print(f"合并 {len(files)} 个分片:", flush=True)
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        print(f"    {os.path.basename(f)}: {len(d['classes'])} 类 -> {', '.join(d['classes'][:6])}"
              f"{' ...' if len(d['classes']) > 6 else ''}", flush=True)

    per_class, scores = {}, {}
    classes, elapsed = [], 0.0
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        classes += [c for c in d["classes"] if c not in classes]
        elapsed += float(d.get("elapsed_min", 0))
        for cat, m in d.get("per_class", {}).items():
            per_class.setdefault(cat, {}).update(m)
        for name, ps in d.get("pooled_scores", {}).items():
            s = scores.setdefault(name, {"s": [], "y": []})
            s["s"] += ps["s"]
            s["y"] += ps["y"]

    names = [c.name for c in CONFIGS]
    macro, pool = {}, {}
    for name in names:
        vals = [v[name] for v in per_class.values() if name in v]
        if vals:
            macro[name] = {k: float(np.mean([v[k] for v in vals])) for k in METRIC_ORDER}
            macro[name]["n"] = len(vals)
        if name in scores and len(scores[name]["y"]) > 0:
            y = np.asarray(scores[name]["y"], dtype=np.int64)
            s = np.asarray(scores[name]["s"], dtype=np.float64)
            ok = y.sum() > 0 and (y == 0).sum() > 0
            pool[name] = {"g_i_ap": _ap(y, s) if ok else 0.0,
                          "g_i_f1": _max_f1(y, s) if ok else 0.0,
                          "n": int(len(y))}

    print("\n" + BAR, flush=True)
    print(f"最终汇总 · {len(per_class)} 个类别(分片累计运行 {elapsed:.1f} 分钟机时)", flush=True)
    print(BAR, flush=True)
    print(f"{'配置':<22}" + "".join(f"{METRIC_LABEL[k]:>10}" for k in METRIC_ORDER)
          + f"{'ΔP-AP':>10}{'ΔI-AP':>10}", flush=True)
    print("-" * 108, flush=True)
    ref = macro.get("Full Model")
    for name in names:
        if name not in macro:
            continue
        m = macro[name]
        if ref and name != "Full Model":
            tail = f"{m['p_ap'] - ref['p_ap']:>+10.4f}{m['i_ap'] - ref['i_ap']:>+10.4f}"
        else:
            tail = f"{'基准':>10}{'—':>10}"
        print(f"{name:<22}" + "".join(f"{m[k]:>10.4f}" for k in METRIC_ORDER) + tail, flush=True)
    print(BAR, flush=True)
    print("跨类池化图像级指标(全部类别测试图混算 —— RCIC 的作用面)", flush=True)
    print(f"{'配置':<22}{'池化I-AP':>12}{'池化I-F1':>12}{'图数':>10}{'Δ池化I-AP':>14}", flush=True)
    print("-" * 108, flush=True)
    gref = pool.get("Full Model", {}).get("g_i_ap")
    for name in names:
        if name not in pool:
            continue
        d = f"{pool[name]['g_i_ap'] - gref:>+14.4f}" if gref is not None else f"{'基准':>14}"
        print(f"{name:<22}{pool[name]['g_i_ap']:>12.4f}{pool[name]['g_i_f1']:>12.4f}"
              f"{pool[name]['n']:>10}{d}", flush=True)
    print(BAR, flush=True)
    print("读法: Δ 为该配置相对 Full Model 的变化。Δ 越负 → 被消融模块贡献越大;Δ≈0 → 该模块没起作用。", flush=True)

    merged = {"classes": sorted(per_class.keys()), "macro": macro, "pooled": pool,
              "per_class": per_class}
    jp = os.path.join(args.out, "ablation_results_merged.json")
    json.dump(merged, open(jp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    cp = os.path.join(args.out, "ablation_macro_merged.csv")
    with open(cp, "w", encoding="utf-8-sig") as f:
        f.write("config," + ",".join(METRIC_ORDER) + ",pooled_i_ap,pooled_i_f1\n")
        for name in names:
            if name in macro:
                f.write(name + "," + ",".join(f"{macro[name][k]:.6f}" for k in METRIC_ORDER)
                        + f",{pool.get(name, {}).get('g_i_ap', 0):.6f},"
                        + f"{pool.get(name, {}).get('g_i_f1', 0):.6f}\n")
    print(f"\n合并结果: {jp}\n汇总表:   {cp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
