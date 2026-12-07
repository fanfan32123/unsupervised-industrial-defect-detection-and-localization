# -*- coding: utf-8 -*-
"""v66 无监督异常检测 —— 模块消融实验主入口。

每个配置跑完立刻把该类结果打到终端;全部类跑完再打 8 行宏平均汇总 + 相对 Full 的增减。

用法:
    PY=<python>=3.10 with torch>=2.0
    $PY run_ablation.py --dataset /path/to/dataset_root --device cuda
    $PY run_ablation.py --classes cloth3 ceramic_wafer          # 先冒烟两类
    $PY run_ablation.py --only "w/o LRNP" "w/o RCIC"            # 只跑指定配置
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "third_party" / "dinov2")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch

from runtime_backbone import LocalDINOv2Backbone, FixedFeatureProjector
from abl.configs import CONFIGS, DEFAULTS, METRIC_ORDER, METRIC_LABEL, AblConfig
from abl.data import prepare_class
from abl import pipeline as pl

BAR = "=" * 108


def parse_args():
    a = argparse.ArgumentParser(description="v66 模块消融实验", formatter_class=argparse.RawTextHelpFormatter)
    a.add_argument("--dataset", default="/path/to/dataset_root", help="数据集根目录(下含 30 个类别子目录)")
    a.add_argument("--classes", nargs="*", default=None, help="类别名;缺省=自动扫描数据集全部类别")
    a.add_argument("--only", nargs="*", default=None, help="只跑这些配置名(缺省=全部 8 个)")
    a.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    a.add_argument("--cache", default=str(HERE / "cache"), help="特征/LRNP/原型缓存目录")
    a.add_argument("--out", default=str(HERE / "results"), help="结果输出目录")
    a.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    a.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    a.add_argument("--max-train", type=int, default=0, help="每类最多用多少张 OK 图(0=全部)")
    a.add_argument("--max-test", type=int, default=0, help="每类最多评多少张 test(0=全部)")
    a.add_argument("--resize", default="bilinear", choices=["bilinear", "bicubic"],
                   help="与 v14_full30.py 保持一致用 bilinear(默认)")
    a.add_argument("--no-cache", action="store_true", help="忽略磁盘缓存,重抽特征")
    a.add_argument("--tag", default="", help="结果文件名后缀(并行分片时用,如 part0)")
    a.add_argument("--label", default="", help="自定义单配置扫描时的配置名(配合 --set)")
    a.add_argument("--set", dest="sets", nargs="*", default=[], metavar="KEY=VALUE",
                   help="覆盖默认超参,生成一个自定义配置(用于权重扫描,如 --set recon_weight=0.3 proto_weight=0.7)")
    a.add_argument("--list-classes", action="store_true", help="只列出数据集里可评测的类别")
    return a.parse_args()


def _coerce(v):
    s = str(v).strip()
    if "," in s:
        return tuple(_coerce(x) for x in s.split(","))
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    return s


def build_configs(args):
    """--set 给定则只跑这一个自定义配置;否则跑指定的消融子集。"""
    if args.sets:
        ov = {}
        for kv in args.sets:
            if "=" not in kv:
                raise SystemExit(f"[FATAL] --set 需要 KEY=VALUE 形式,收到 {kv!r}")
            k, v = kv.split("=", 1)
            if k not in DEFAULTS:
                raise SystemExit(f"[FATAL] 未知超参 {k!r};可选: {sorted(DEFAULTS)}")
            ov[k] = _coerce(v)
        label = args.label or ("custom:" + ",".join(f"{k}={v}" for k, v in ov.items()))
        return [AblConfig(label, "自定义超参扫描", "扫描", ov)]
    return [c for c in CONFIGS if (args.only is None or c.name in args.only)]


def resolve_device(name):
    if name == "cuda":
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scan_classes(root: Path, require_gt: bool = True):
    from abl.data import find_train_images, find_test_samples
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        tr = find_train_images(d)
        ts = find_test_samples(d) if (d / "test").is_dir() else []
        ok = bool(tr) and bool(ts)
        if require_gt:
            ok = ok and any(s["gt"] is not None for s in ts)
        if ok:
            out.append(d.name)
    return out


def fmt_row(name, m, width=22):
    return f"{name:<{width}}" + "".join(f"{m[k]:>10.4f}" for k in METRIC_ORDER)


def main():
    args = parse_args()
    root = Path(args.dataset)
    if not root.is_dir():
        print(f"[FATAL] 数据集目录不存在: {root}", flush=True)
        return 2
    classes = args.classes or scan_classes(root)
    if not classes:
        print(f"[FATAL] 在 {root} 下没找到含 train/good + test + ground_truth 的类别目录", flush=True)
        print("        目录树(前 2 层):", flush=True)
        for d in sorted(root.iterdir())[:20]:
            print(f"          {d.name}/", *[f"            {c.name}/" for c in sorted(d.iterdir())[:8] if c.is_dir()], sep="\n", flush=True)
        return 2
    if args.list_classes:
        print(f"{root} 下可评测类别 {len(classes)} 个:", flush=True)
        for c in classes:
            print("   ", c, flush=True)
        return 0

    cfgs = build_configs(args)
    if not cfgs:
        print(f"[FATAL] --only 里的配置名都不认识。可选: {[c.name for c in CONFIGS]}", flush=True)
        return 2

    device = resolve_device(args.device)
    torch.set_grad_enabled(True)
    print(BAR, flush=True)
    print("v66 模块消融实验", flush=True)
    print(f"  数据集      : {root}", flush=True)
    print(f"  类别        : {len(classes)} 个 -> {', '.join(classes[:8])}{' ...' if len(classes) > 8 else ''}", flush=True)
    print(f"  配置        : {len(cfgs)} 个 -> {', '.join(c.name for c in cfgs)}", flush=True)
    print(f"  设备        : {device}   torch={torch.__version__}", flush=True)
    print(f"  训练超参    : epochs={args.epochs} batch={args.batch_size} seed={DEFAULTS['seed']} "
          f"image_size={DEFAULTS['image_size']} resize={args.resize}", flush=True)
    print(f"  评测口径    : 与 _ssh/v14_full30.py 逐字一致(像素按类内全像素池化;F1 取 PR 曲线最大值)", flush=True)
    print(BAR, flush=True)

    # 骨干与投影:整个消融只加载一次
    backbone = LocalDINOv2Backbone(HERE / "third_party" / "dinov2",
                                   HERE / "weights" / "dinov2_vits14_pretrain.pth",
                                   last_n_layers=DEFAULTS["last_n_layers"]).to(device).eval()
    projector = FixedFeatureProjector(backbone.embed_dim, DEFAULTS["feature_dim"],
                                      DEFAULTS["last_n_layers"], DEFAULTS["seed"]).to(device).eval()
    print(f"[backbone] DINOv2 ViT-S/14 已加载, embed_dim={backbone.embed_dim}, "
          f"token 网格={DEFAULTS['image_size'] // 14}x{DEFAULTS['image_size'] // 14}", flush=True)

    cache_dir = Path(args.cache); cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    use_cache = not args.no_cache

    agg = {c.name: [] for c in cfgs}
    pooled = {c.name: {"s": [], "y": []} for c in cfgs}     # 跨类池化的逐图分数/标签
    per_class = {}
    t_all = time.time()

    for ci, cat in enumerate(classes, 1):
        print(f"\n### [{ci}/{len(classes)}] {cat}", flush=True)
        base = dict(DEFAULTS, epochs=args.epochs, batch_size=args.batch_size)
        try:
            blob = prepare_class(cat, root, cache_dir, backbone, projector, base, device,
                                 args.resize, use_cache, args.max_train, args.max_test, log=print)
        except Exception as exc:
            print(f"  [{cat}] 跳过(数据准备失败): {type(exc).__name__}: {exc}", flush=True)
            continue
        train_z, test_z = blob["train_z"], blob["test_z"]
        labels = blob["labels"]; gt = blob["gt"]; orig_hw = [tuple(x) for x in blob["orig_hw"]]

        # 原型与 LRNP 权重:与消融开关无关的部分只算一次并落盘
        pp = cache_dir / f"{cat}_proto.pt"
        if use_cache and pp.is_file():
            pack = torch.load(pp, map_location="cpu")
            print("  原型缓存命中", flush=True)
        else:
            t = time.time()
            pack = pl.fit_prototypes(train_z, base, device, log=print)
            torch.save(pack, pp)
            print(f"  原型构建完成 {time.time() - t:.1f}s "
                  f"(全局 {pack['global'].shape[0]} 个,位置 {len(pack['position'])} 区 × "
                  f"{next(iter(pack['position'].values())).shape[0]} 个,reliability="
                  f"{pack['position_reliability']:.3f})", flush=True)
        reliability = float(pack.get("position_reliability", 0.0))

        lrnp_cache, scorer_cache, cal_cache = {}, {}, {}

        def get_lrnp(variant):
            if variant not in lrnp_cache:
                pc = cache_dir / f"{cat}_lrnp_{variant}.pt"
                if variant == "none":
                    lrnp_cache[variant] = pl.make_reconstructor(base, device)
                elif use_cache and pc.is_file():
                    m = pl.make_reconstructor(base, device)
                    m.load_state_dict(torch.load(pc, map_location="cpu"))
                    m.eval()
                    lrnp_cache[variant] = m
                    print(f"  LRNP({variant}) 缓存命中", flush=True)
                else:
                    cfgv = dict(base)
                    if variant == "B":
                        cfgv["perturb_prob"] = 0.0
                    state = pl.train_lrnp(train_z, cfgv, device, tag=f"[{variant}] ", log=print)
                    m = pl.make_reconstructor(base, device)
                    m.load_state_dict(state); m.eval()
                    torch.save(state, pc)
                    lrnp_cache[variant] = m
            return lrnp_cache[variant]

        print(f"  {'配置':<20}" + "".join(f"{METRIC_LABEL[k]:>10}" for k in METRIC_ORDER)
              + f"{'秒':>8}", flush=True)
        for c in cfgs:
            cfg = c.merged()
            fp = c.fingerprint()
            t = time.time()
            try:
                model = get_lrnp(c.lrnp_variant)
                if fp not in scorer_cache:
                    scorer_cache[fp] = pl.build_scorer(cfg, device)
                scorer = scorer_cache[fp]
                if fp not in cal_cache:
                    cal_cache[fp] = pl.fit_calibration(train_z, model, scorer, pack, cfg,
                                                       device, c.uses_recon, reliability, log=lambda *a: None)
                stats = cal_cache[fp]
                m = pl.evaluate_config(test_z, labels, gt, orig_hw, model, scorer, pack,
                                       stats, cfg, device, c.uses_recon)
            except Exception as exc:
                print(f"  {c.name:<20} ERROR {type(exc).__name__}: {str(exc)[:80]}", flush=True)
                continue
            el = time.time() - t
            pooled[c.name]["s"].extend(m.pop("img_scores"))
            pooled[c.name]["y"].extend(m.pop("img_labels"))
            agg[c.name].append(m)
            per_class.setdefault(cat, {})[c.name] = m
            print(fmt_row(c.name, m) + f"{el:>8.1f}", flush=True)

    # ------------------------- 宏平均汇总 -------------------------
    if not any(agg.values()):
        print("\n[FATAL] 没有任何类跑成功,见上方错误。", flush=True)
        return 1
    macro = {}
    for name, lst in agg.items():
        if lst:
            macro[name] = {k: float(np.mean([x[k] for x in lst])) for k in METRIC_ORDER}
            macro[name]["n"] = len(lst)
    print("\n" + BAR, flush=True)
    print(f"30 类宏平均汇总(实际成功 {max(v['n'] for v in macro.values())} 类,"
          f"总耗时 {(time.time() - t_all) / 60:.1f} 分钟)", flush=True)
    print(BAR, flush=True)
    print(f"{'配置':<22}" + "".join(f"{METRIC_LABEL[k]:>10}" for k in METRIC_ORDER)
          + f"{'ΔP-AP':>10}{'ΔI-AP':>10}", flush=True)
    print("-" * 108, flush=True)
    ref = macro.get("Full Model")
    for c in cfgs:
        if c.name not in macro:
            continue
        m = macro[c.name]
        if ref and c.name != "Full Model":
            d_ap, d_iap = m["p_ap"] - ref["p_ap"], m["i_ap"] - ref["i_ap"]
            tail = f"{d_ap:>+10.4f}{d_iap:>+10.4f}"
        else:
            tail = f"{'基准':>10}{'—':>10}"
        print(fmt_row(c.name, m) + tail, flush=True)
    print(BAR, flush=True)
    # ---- 跨类池化图像级指标(RCIC 这类「类间归一化」只能在这里起作用) ----
    from abl.metrics import _ap, _max_f1
    pool = {}
    for name, p in pooled.items():
        y = np.asarray(p["y"], dtype=np.int64)
        s = np.asarray(p["s"], dtype=np.float64)
        if y.sum() > 0 and (y == 0).sum() > 0:
            pool[name] = {"g_i_ap": _ap(y, s), "g_i_f1": _max_f1(y, s), "n": int(len(y))}
        else:
            pool[name] = {"g_i_ap": 0.0, "g_i_f1": 0.0, "n": int(len(y))}
    print("跨类池化图像级指标 —— 全部类别的测试图混在一起算(这才是 RCIC 的作用面)", flush=True)
    print(f"{'配置':<22}{'池化I-AP':>12}{'池化I-F1':>12}{'图数':>10}{'Δ池化I-AP':>14}", flush=True)
    print("-" * 108, flush=True)
    gref = pool.get("Full Model", {}).get("g_i_ap")
    for c in cfgs:
        if c.name not in pool:
            continue
        d = f"{pool[c.name]['g_i_ap'] - gref:>+14.4f}" if gref is not None else f"{'基准':>14}"
        print(f"{c.name:<22}{pool[c.name]['g_i_ap']:>12.4f}{pool[c.name]['g_i_f1']:>12.4f}"
              f"{pool[c.name]['n']:>10}{d}", flush=True)
    print(BAR, flush=True)
    print("读法: Δ 为该配置相对 Full Model 的变化。Δ 越负 → 被消融的模块贡献越大;"
          "Δ≈0 → 该模块在此数据集上没起作用。", flush=True)
    print("      注意: 类内 I-AP/I-F1 对「类内单调变换」不变,所以 RCIC 的差别只在下面这张池化表里体现。", flush=True)
    print("各配置验证的问题:", flush=True)
    for c in cfgs:
        print(f"    {c.name:<22}({c.priority:>3}) {c.question}", flush=True)

    tag = ("_" + args.tag) if args.tag else ""
    payload = {"dataset": str(root), "device": str(device), "classes": classes,
               "configs": [c.name for c in cfgs],
               "macro": macro, "pooled": pool, "per_class": per_class,
               "pooled_scores": {k: {"s": v["s"], "y": v["y"]} for k, v in pooled.items()},
               "defaults": {k: (list(v) if isinstance(v, tuple) else v) for k, v in DEFAULTS.items()},
               "elapsed_min": (time.time() - t_all) / 60.0}
    jpath = out_dir / f"ablation_results{tag}.json"
    jpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    cpath = out_dir / f"ablation_macro{tag}.csv"
    with cpath.open("w", encoding="utf-8-sig") as f:
        f.write("config," + ",".join(METRIC_ORDER) + ",pooled_i_ap,pooled_i_f1\n")
        for c in cfgs:
            if c.name in macro:
                f.write(c.name + "," + ",".join(f"{macro[c.name][k]:.6f}" for k in METRIC_ORDER)
                        + f",{pool[c.name]['g_i_ap']:.6f},{pool[c.name]['g_i_f1']:.6f}\n")
    print(f"\n明细已保存: {jpath}\n汇总表: {cpath}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
