# -*- coding: utf-8 -*-
"""对合并结果做覆盖校验 + 分组分析。用法: python analyze_ablation.py [merged.json]"""
import json
import sys
from collections import Counter

import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else "results/ablation_results_merged.json"
d = json.load(open(PATH, encoding="utf-8"))
pc = d["per_class"]
CONFIGS = ["Full Model", "w/o LRNP", "w/o PAPR", "w/o DCR", "w/o PPMF",
           "w/o SRPC", "w/o RCIC", "w/o Pseudo-Anomaly"]
MET = ["p_ap", "p_f1", "p_aupro", "i_ap", "i_f1"]

print(f"类别数 = {len(pc)}")
bad = {c: sorted(set(pc[c]) - set(CONFIGS)) for c in pc}
missing = {c: sorted(set(CONFIGS) - set(pc[c])) for c in pc}
print("缺配置的分类:", {k: v for k, v in missing.items() if v} or "无")
print("多余键的分类:", {k: v for k, v in bad.items() if v} or "无")
n = sum(len(v) for v in pc.values())
print(f"分类×配置单元总数 = {n}(应为 {len(pc)}×{len(CONFIGS)} = {len(pc)*len(CONFIGS)})")


def macro(cats, cfg, metric):
    return float(np.mean([pc[c][cfg][metric] for c in cats if cfg in pc[c]]))


ALL = sorted(pc)
NO_CER = [c for c in ALL if c != "ceramic_wafer"]
print("\n=== 宏平均:全 30 类 vs 去掉 ceramic_wafer(极端长尾类敏感性)===")
print(f"{'配置':<22}{'P-AP(30)':>10}{'P-AP(29)':>10}{'Δ':>9}{'I-AP(30)':>10}{'I-AP(29)':>10}")
for cfg in CONFIGS:
    row = [macro(ALL, cfg, m) for m in MET]
    r29 = [macro(NO_CER, cfg, m) for m in MET]
    print(f"{cfg:<22}{row[0]:>10.4f}{r29[0]:>10.4f}{r29[0]-row[0]:>+9.4f}"
          f"{row[3]:>10.4f}{r29[3]:>10.4f}")

print("\n=== 逐类胜负:w/o LRNP vs Full(P-AP)===")
w = [(c, pc[c]["w/o LRNP"]["p_ap"] - pc[c]["Full Model"]["p_ap"]) for c in ALL]
w.sort(key=lambda x: -x[1])
up = [x for x in w if x[1] > 0.005]
dn = [x for x in w if x[1] < -0.005]
print(f"变好 {len(up)} 类 / 变差 {len(dn)} 类 / 基本持平 {len(w)-len(up)-len(dn)} 类")
print("  变好最多 5:", [(c, f"{v:+.4f}") for c, v in w[:5]])
print("  变差最多 5:", [(c, f"{v:+.4f}") for c, v in w[-5:]])

print("\n=== 逐类胜负:w/o SRPC vs Full(P-AP)===")
s = [(c, pc[c]["w/o SRPC"]["p_ap"] - pc[c]["Full Model"]["p_ap"]) for c in ALL]
s.sort(key=lambda x: x[1])
print(f"变差 {len([x for x in s if x[1] < -0.005])} 类 / 变好 {len([x for x in s if x[1] > 0.005])} 类")
print("  依赖最强 5:", [(c, f"{v:+.4f}") for c, v in s[:5]])
print("  依赖最弱 5:", [(c, f"{v:+.4f}") for c, v in s[-5:]])

print("\n=== 其余模块的逐类胜负计数(>±0.005 才算胜负)===")
for cfg in ["w/o PAPR", "w/o DCR", "w/o PPMF", "w/o Pseudo-Anomaly"]:
    t = [(c, pc[c][cfg]["p_ap"] - pc[c]["Full Model"]["p_ap"]) for c in ALL]
    print(f"  {cfg:<20} 变差 {len([x for x in t if x[1] < -0.005]):>2} 类  "
          f"变好 {len([x for x in t if x[1] > 0.005]):>2} 类  "
          f"平均 {np.mean([x[1] for x in t]):+.4f}")

print("\n=== Full Model 最弱 / 最强 8 类(P-AP)===")
rank = sorted(ALL, key=lambda c: pc[c]["Full Model"]["p_ap"])
print("  最弱:", [(c, f"{pc[c]['Full Model']['p_ap']:.4f}") for c in rank[:8]])
print("  最强:", [(c, f"{pc[c]['Full Model']['p_ap']:.4f}") for c in rank[-8:]])

best = {c: max(CONFIGS, key=lambda k: pc[c][k]["p_ap"]) for c in ALL}
print("\n=== 每类 P-AP 最优配置分布(逐类调参的上限参考)===")
for k, v in Counter(best.values()).most_common():
    print(f"  {k:<22} {v:>2} 类")
oracle = float(np.mean([max(pc[c][k]["p_ap"] for k in CONFIGS) for c in ALL]))
print(f"  逐类取最优的 P-AP 宏平均(oracle)= {oracle:.4f}  "
      f"(Full = {macro(ALL, 'Full Model', 'p_ap'):.4f},差 {oracle - macro(ALL, 'Full Model', 'p_ap'):+.4f})")
