# -*- coding: utf-8 -*-
"""合并 recon_weight 配比扫描:5 个点 rw ∈ {0.0, 0.3, 0.5, 0.7, 1.0}。

rw=0.0 取自消融的 w/o LRNP,rw=0.7 取自消融的 Full Model(两者不重跑),
rw=0.3/0.5/1.0 来自 scan*.json。proto_weight 恒为 1 − rw,detail_weight 固定 0.18。

用法: python analyze_scan.py <消融merged.json> <scan结果目录>
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

ABL = sys.argv[1] if len(sys.argv) > 1 else "results/ablation_results_merged.json"
SCAN_DIR = sys.argv[2] if len(sys.argv) > 2 else "results"

abl = json.load(open(ABL, encoding="utf-8"))["per_class"]
CATS = sorted(abl)

PTS = [("0.0", None), ("0.3", "rw0.3"), ("0.5", "rw0.5"), ("0.7", None), ("1.0", "rw1.0")]
SRC = {"0.0": ("abl", "w/o LRNP"), "0.7": ("abl", "Full Model")}
scan = {}
for f in sorted(glob.glob(os.path.join(SCAN_DIR, "ablation_results_scan*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    for cat, m in d.get("per_class", {}).items():
        for cfg, vals in m.items():
            scan.setdefault(cat, {})[cfg] = vals

for lbl, name in PTS:
    if name and name not in {c for v in scan.values() for c in v}:
        print(f"[FATAL] 扫描点 {name} 没有任何结果")
        sys.exit(1)

def get(cat, rw):
    if rw in SRC:
        return abl[cat][SRC[rw][1]]
    return scan.get(cat, {}).get(f"rw{rw}")

MET = ["p_ap", "p_f1", "p_aupro", "i_ap", "i_f1"]
print(f"类别数 = {len(CATS)}")
missing = {c: [rw for rw, _ in PTS if get(c, rw) is None] for c in CATS}
bad = {k: v for k, v in missing.items() if v}
print("缺点位:", bad or "无")
print(f"覆盖: {len(CATS)} 类 × 5 个 rw 点位 = {sum(5 for c in CATS if not missing[c])} 个单元")

print("\n===== rw 扫描宏平均(proto_weight = 1 - rw,detail_weight 固定 0.18)=====")
print(f"{'recon_weight':<14}" + "".join(f"{m:>10}" for m in MET) + f"{'ΔP-AP vs 0.7':>14}")
base = {m: float(np.mean([get(c, "0.7")[m] for c in CATS])) for m in MET}
for rw, _ in PTS:
    vals = {m: float(np.mean([get(c, rw)[m] for c in CATS])) for m in MET}
    tag = {"0.0": "0.0 (=w/o LRNP)", "0.7": "0.7 (=Full)"}.get(rw, rw)
    print(f"{tag:<14}" + "".join(f"{vals[m]:>10.4f}" for m in MET)
          + f"{vals['p_ap'] - base['p_ap']:>+14.4f}")

print("\n===== 每类最优 rw 分布 =====")
best = {c: max((rw for rw, _ in PTS), key=lambda r: get(c, r)["p_ap"]) for c in CATS}
for rw, _ in PTS:
    n = sum(1 for v in best.values() if v == rw)
    print(f"  rw={rw:<4} {n:>2} 类")
oracle = float(np.mean([max(get(c, rw)["p_ap"] for rw, _ in PTS) for c in CATS]))
print(f"  逐类取最优 rw 的 P-AP(oracle)= {oracle:.4f}  vs 全局 0.7 = {base['p_ap']:.4f} "
      f"({oracle - base['p_ap']:+.4f})  vs 全局最优单点 = "
      f"{max(float(np.mean([get(c, rw)['p_ap'] for c in CATS])) for rw, _ in PTS):.4f}")

print("\n===== 逐类 rw 曲线(P-AP)=====")
print("| 类别 | " + " | ".join(f"rw{r}" for r, _ in PTS) + " | 最优 |")
print("|" + "---|" * 7)
for c in sorted(CATS, key=lambda x: get(x, "0.7")["p_ap"]):
    v = [get(c, rw)["p_ap"] for rw, _ in PTS]
    bi = v.index(max(v))
    cells = [f"**{x:.4f}**" if i == bi else f"{x:.4f}" for i, x in enumerate(v)]
    print(f"| {c} | " + " | ".join(cells) + f" | {PTS[bi][0]} |")

print("\n===== 与 rw=0.7 的逐类胜负(阈值 ±0.005)=====")
for rw, _ in PTS:
    if rw == "0.7":
        continue
    t = [(c, get(c, rw)["p_ap"] - get(c, "0.7")["p_ap"]) for c in CATS]
    print(f"  rw={rw:<4} 变好 {len([x for x in t if x[1] > 0.005]):>2} 类  "
          f"变差 {len([x for x in t if x[1] < -0.005]):>2} 类  "
          f"持平 {len([x for x in t if abs(x[1]) <= 0.005]):>2} 类  "
          f"净 {np.mean([x[1] for x in t]):+.4f}")

json.dump({c: {rw: get(c, rw) for rw, _ in PTS} for c in CATS},
          open(os.path.join(SCAN_DIR, "rw_scan_merged.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"\n已保存 {os.path.join(SCAN_DIR, 'rw_scan_merged.json')}")
