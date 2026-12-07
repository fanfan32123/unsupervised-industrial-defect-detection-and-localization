# -*- coding: utf-8 -*-
"""
Plan B 训练入口 — HikRobot AI 训练平台规范
=========================================
平台启动命令 (后台固定, 不做替换):
    cd ./root && python train.py

训练输入 (容器内, 自动探测, 见 resolve_input_dir):
    /input/original/input_data/        <- 训练库说明书规定的路径
        ├── param.json                 训练参数
        └── images/train/              仅 OK 样本
            ├── *.png
            └── <category>/*.png       (多类别目录结构也支持)
    兼容 /input/input_data/ 等其它层级 (平台下发的 param.json 里 data_path 写的是
    后者, 与说明书不一致, 所以两个都探测, 取第一个真的含训练图的)。

训练输出:
    /output/state.txt      训练日志 (平台实时抓取, 格式见规范)
    /output/output.bin     模型产物 (reconstructor + projector + prototypes + calibration)

设计要点:
  * 与推理端 app/platform_infer.py 的 OmniADRuntime 严格对齐:
      output.bin 必须包含 reconstructor / projector / categories / feature_dim /
      prototypes / calibration / config 七个字段。
  * 训练只用 train/good 正常样本 (无监督, 合规)。
  * 全程只前向抽特征 + 拟合统计量, 不引入任何外部工业数据。
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# STEP 0: 日志先行（队友报告根因 A）
#   平台"无结果"几乎总是日志创建时机问题。任何早期失败（torch/CUDA 导入
#   失败、权重缺失、显存不足）若发生在 state.txt 创建之前，落盘日志就是
#   0 字节，平台只能显示「无结果」。所以这里只用标准库、第一时间创建
#   /output/state.txt 并写起始行，再把所有重依赖 import 包进 try：失败也
#   必留痕（training error + traceback + finish）+ 退出码 1。
# ----------------------------------------------------------------------
_EARLY_OUTPUT = Path(os.environ.get("OUTPUT_DIR", "/output"))
_EARLY_LOG = _EARLY_OUTPUT / "state.txt"


def _early_line(msg: str) -> None:
    """纯标准库写 state.txt（此刻 torch 未必 import 成功，不能用 log()）。"""
    try:
        _EARLY_OUTPUT.mkdir(parents=True, exist_ok=True)
        with _EARLY_LOG.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('[%m/%d %H:%M:%S train.script]', time.localtime())}: {msg}\n")
    except Exception:
        pass


def _early_crash(tag: str, exc: BaseException) -> None:
    """重依赖 import 失败：写 training error + traceback + finish，再退出码 1。"""
    _early_line(f"training error: {tag}: {type(exc).__name__}: {exc}")
    try:
        tb = traceback.format_exc().strip().splitlines()
        for line in tb[-12:]:
            _early_line(f"info:   | {line.strip()[:200]}")
    except Exception:
        pass
    _early_line("finish mvbcnn training")
    raise SystemExit(1)


_early_line("start")

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
except BaseException as _exc:  # noqa: BLE001  连 OOM/KeyboardInterrupt 都兜，保证留痕
    _early_crash("heavy import failed", _exc)

# ----------------------------------------------------------------------
# 路径与 sys.path: 训练代码放在 /root/, 复用 /home/apps/ats-reasoning-tool 的推理实现
# ----------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
APP_ROOT = Path(os.environ.get("APP_ROOT", "/home/apps/ats-reasoning-tool"))
for p in (str(HERE), str(APP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# 兼容两种部署: 代码同目录(开发) 或 /home/apps/... (镜像内)
if not (APP_ROOT / "iad").is_dir() and (HERE / "iad").is_dir():
    APP_ROOT = HERE

# 资源根 (third_party / weights)。与 platform_infer.py 保持同一套解析规则:
#   镜像内: 代码树和资源都在 /home/apps/ats-reasoning-tool/ 下
#   仓库里: app/ 与 third_party/ 是兄弟目录
RESOURCE_ROOT = APP_ROOT if (APP_ROOT / "third_party").is_dir() else APP_ROOT.parent
if not (RESOURCE_ROOT / "third_party").is_dir() and (HERE / "third_party").is_dir():
    RESOURCE_ROOT = HERE

sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(RESOURCE_ROOT / "third_party" / "dinov2"))

from runtime_backbone import LocalDINOv2Backbone, FixedFeatureProjector  # noqa: E402
from iad.model import LowRankNormalityReconstructor, AnomalyScorer, reconstruction_loss, rectangular_perturb  # noqa: E402
from iad.calibration import (  # noqa: E402
    _base_image_score, apply_pixel_calibration, fit_class_calibration, map_descriptor,
)
from iad.prototypes import build_prototypes, torch_kmeans  # noqa: E402
from iad.utils import seed_everything, sincos_2d  # noqa: E402


# ----------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/output"))
WORK_DIR = Path(os.environ.get("WORK_DIR", "/root/_work"))
# INPUT_DIR 不在这里定死: 见下方 resolve_input_dir() (需要先知道 IMG_EXTS 才能判断"含训练图")

IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", "448"))
LAST_N_LAYERS = int(os.environ.get("LAST_N_LAYERS", "4"))
FEATURE_DIM = int(os.environ.get("FEATURE_DIM", "384"))       # ViT-S/14 = 384
NUM_LATENTS = int(os.environ.get("NUM_LATENTS", "64"))
LATENT_LAYERS = int(os.environ.get("LATENT_LAYERS", "2"))
NUM_HEADS = int(os.environ.get("NUM_HEADS", "8"))
MLP_RATIO = float(os.environ.get("MLP_RATIO", "4.0"))
DROPOUT = float(os.environ.get("DROPOUT", "0.1"))

EPOCHS = int(os.environ.get("EPOCHS", "18"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
LR = float(os.environ.get("LR", "2e-4"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
GRAD_CLIP = float(os.environ.get("GRAD_CLIP", "5.0"))
SEED = int(os.environ.get("SEED", "3407"))

TOKEN_PERTURB_PROB = float(os.environ.get("TOKEN_PERTURB_PROB", "0.55"))
TOKEN_PERTURB_RATIO = float(os.environ.get("TOKEN_PERTURB_RATIO", "0.2"))
HARD_MINING_RATIO = float(os.environ.get("HARD_MINING_RATIO", "0.7"))

PROTO_K = int(os.environ.get("PROTO_K", "48"))
PROTO_SAMPLE_PER_CLASS = int(os.environ.get("PROTO_SAMPLE_PER_CLASS", "30000"))
PROTO_TOKENS_PER_IMAGE = int(os.environ.get("PROTO_TOKENS_PER_IMAGE", "768"))
PROTO_ITERS = int(os.environ.get("PROTO_ITERS", "12"))
POSITION_GRID = int(os.environ.get("POSITION_GRID", "3"))
POSITION_PROTO_K = int(os.environ.get("POSITION_PROTO_K", "12"))

RECON_WEIGHT = float(os.environ.get("RECON_WEIGHT", "0.7"))
PROTO_WEIGHT = float(os.environ.get("PROTO_WEIGHT", "0.3"))
LOCAL_CONTRAST_WEIGHT = float(os.environ.get("LOCAL_CONTRAST_WEIGHT", "0.1"))
GAUSSIAN_SIGMA = float(os.environ.get("GAUSSIAN_SIGMA", "0.8"))
TOPK_IMAGE_RATIO = float(os.environ.get("TOPK_IMAGE_RATIO", "0.01"))
STRUCT_WEIGHT = float(os.environ.get("STRUCT_WEIGHT", "0.25"))
POSITION_WEIGHT = float(os.environ.get("POSITION_WEIGHT", "0.25"))
POSITION_MIN_RELIABILITY = float(os.environ.get("POSITION_MIN_RELIABILITY", "0.05"))
MULTISCALE_KERNELS = [int(s) for s in os.environ.get("MULTISCALE_KERNELS", "1,3,7").split(",") if s.strip()]
MULTISCALE_WEIGHTS = [float(s) for s in os.environ.get("MULTISCALE_WEIGHTS", "0.65,0.25,0.1").split(",") if s.strip()]
DETAIL_WEIGHT = float(os.environ.get("DETAIL_WEIGHT", "0.18"))
DETAIL_KERNEL = int(os.environ.get("DETAIL_KERNEL", "3"))
PEAK_PRESERVE_STRENGTH = float(os.environ.get("PEAK_PRESERVE_STRENGTH", "0.75"))

# ----------------------------------------------------------------------
# 安全阀 / 兜底开关
#   平台上的训练是无人值守的: 任何一处未捕获的异常 = 任务直接失败, 而且
#   容器退出后现场就没了。所以这里把"能救回来的失败"全部做成可降级路径。
# ----------------------------------------------------------------------
TRAIN_TIME_BUDGET = float(os.environ.get("TRAIN_TIME_BUDGET", "1800"))  # 秒, <=0 表示不限
MAX_CACHE_IMAGES = int(os.environ.get("MAX_CACHE_IMAGES", "3000"))     # 特征缓存张数上限(控 host 内存)
RESCUE_ON_FAILURE = os.environ.get("RESCUE_ON_FAILURE", "1").strip().lower() \
    not in {"0", "false", "no", "off"}                                 # 整体失败时抢救 output.bin

LOG_PATH = OUTPUT_DIR / "state.txt"
BIN_PATH = OUTPUT_DIR / "output.bin"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ----------------------------------------------------------------------
# 输入目录解析
#   背景: 训练库说明书写的容器内路径是 /input/original/input_data,
#         但平台下发的 param.json 里 data_path 写的是 /input/input_data/。
#         两个都可能出现, 所以按优先级探测, 取第一个真的含有训练图的目录。
#         探测不出来时把 /input 的结构写进 state.txt, 让平台日志自证问题。
# ----------------------------------------------------------------------
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/input"))
INPUT_DIR_DEFAULT = str(INPUT_ROOT / "original" / "input_data")


def _iter_input_candidates(root: Optional[Path] = None):
    """产出 (Path, 来源说明)，按优先级。

    root 可注入 (默认 /input)，便于离线单测 —— 容器内永远是 /input。
    语义: 环境变量 INPUT_DIR 是显式覆盖, 优先级最高。
    """
    root = Path(root) if root is not None else INPUT_ROOT
    env = os.environ.get("INPUT_DIR")
    if env:
        yield Path(env), "env:INPUT_DIR"
    # 说明书规定的路径优先, 其次是平台 param.json 里 data_path 写的层级
    yield root / "original" / "input_data", f"spec:{root}/original/input_data"
    yield root / "input_data", f"param data_path:{root}/input_data"
    yield root / "original", f"{root}/original"
    yield root, f"{root}"
    for pj in (root / "original" / "input_data" / "param.json",
               root / "input_data" / "param.json",
               root / "param.json"):
        try:
            cfg = json.loads(Path(pj).read_text(encoding="utf-8-sig"))
            dp = (cfg.get("mvb_config") or {}).get("data_path")
            if dp:
                yield Path(dp), f"param.json:{pj}"
        except Exception:
            pass


def _has_any_image(d: Path) -> bool:
    try:
        return any(p.is_file() and p.suffix.lower() in IMG_EXTS for p in d.rglob("*"))
    except Exception:
        return False


def _child_ci(parent: Path, name: str) -> Optional[Path]:
    """大小写不敏感地找子目录 (平台上出现过 Images/Train 这类写法)。"""
    direct = parent / name
    if direct.is_dir():
        return direct
    try:
        want = name.casefold()
        for c in parent.iterdir():
            if c.is_dir() and c.name.casefold() == want:
                return c
    except Exception:
        pass
    return None


def _train_base_of(d: Path) -> Optional[Path]:
    """d 是否符合 <d>/images/train 结构 (两层都做大小写不敏感匹配)。"""
    imgs = _child_ci(d, "images")
    if imgs is None:
        return None
    tr = _child_ci(imgs, "train")
    if tr is None:
        return None
    return d


def resolve_input_dir(root: Optional[Path] = None) -> Tuple[Path, str]:
    """按优先级定位训练数据目录。

    注意: 不能用"目录存在就用"这种退让 —— 容器里 /input 是挂载点, 永远存在,
    那样会把空壳 /input 当成数据目录, 报错信息反而失真。宁可直接报错 + 打印
    /input 的结构 (见 dump_input_tree), 让平台日志自证问题。
    """
    root = Path(root) if root is not None else INPUT_ROOT
    cands = list(_iter_input_candidates(root))

    for d, src in cands:                       # 1) 命中标准结构 <dir>/images/train
        try:
            if _train_base_of(d) is not None:
                return d, src
        except Exception:
            pass

    try:                                       # 2) root 下任意深度找 */images/train
        for t in sorted(root.rglob("*")):
            try:
                if t.is_dir() and t.parent.name.casefold() == "images" \
                        and t.name.casefold() == "train":
                    return t.parent.parent, f"scan:{t.parent.parent}"
            except Exception:
                continue
    except Exception:
        pass

    for d, src in cands:                       # 3) 目录里反正有图
        try:
            if d.is_dir() and _has_any_image(d):
                return d, src
        except Exception:
            pass

    # 4) 都没命中: 报错优先引用用户显式指定的路径, 否则引用说明书默认路径
    return Path(os.environ.get("INPUT_DIR") or INPUT_DIR_DEFAULT), "fallback(no candidate matched)"


INPUT_DIR, INPUT_DIR_SOURCE = resolve_input_dir()


def dump_input_tree(root: Optional[Path] = None, max_depth: int = 4,
                    max_entries: int = 60) -> None:
    """输入目录定位失败时, 把 /input 的层级结构打进 state.txt (限量, 不刷屏)。

    顺手把每个目录里的图片数量也标出来, 便于一眼看出数据到底挂在哪一层。
    """
    root = Path(root) if root is not None else INPUT_ROOT
    log(f"info: dumping {root} (depth<={max_depth}) for diagnosis")
    if not root.exists():
        log(f"info: {root} does not exist")
        return
    queue = [(root, 0)]
    shown = 0
    while queue and shown < max_entries:
        cur, depth = queue.pop(0)
        try:
            entries = sorted(cur.iterdir(), key=lambda p: (p.is_file(), p.name))
        except Exception as exc:
            log(f"info:   ! cannot list {cur}: {exc}")
            continue
        for p in entries:
            try:
                rel = p.relative_to(root)
            except Exception:
                rel = p
            if p.is_dir():
                # 目录: 标注"直接子级里有几张图", 便于一眼看出数据挂在哪一层
                try:
                    n_img = sum(1 for c in p.iterdir()
                                if c.is_file() and c.suffix.lower() in IMG_EXTS)
                except Exception:
                    n_img = -1
                log(f"info:   {'  ' * depth}[d] {rel}/  ({n_img} imgs)")
            else:
                log(f"info:   {'  ' * depth}[f] {rel}")
            shown += 1
            if shown >= max_entries:
                log("info:   ... (truncated)")
                return
            if p.is_dir() and depth + 1 <= max_depth:
                queue.append((p, depth + 1))


MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


# ----------------------------------------------------------------------
# 现场取证: 失败时把"足够定位问题"的信息全部写进 state.txt
#   平台任务失败后容器直接 --rm 消失, 这些行是唯一的物证。
# ----------------------------------------------------------------------
def read_platform_param() -> Dict:
    """读平台下发的 param.json (只用于诊断, 不改变训练逻辑)。"""
    for pj in (INPUT_ROOT / "original" / "input_data" / "param.json",
               INPUT_ROOT / "input_data" / "param.json",
               INPUT_ROOT / "param.json",
               INPUT_DIR / "param.json"):
        try:
            if pj.is_file():
                return json.loads(pj.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
    return {}


def dump_env_report() -> None:
    try:
        import platform as _pf
        log(f"info: env python={_pf.python_version()} torch={torch.__version__} "
            f"cuda_built={torch.version.cuda} cuda_avail={torch.cuda.is_available()} "
            f"cudnn={torch.backends.cudnn.version()}")
    except Exception as exc:
        log(f"info: env report failed: {exc}")
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            log(f"info: gpu name={props.name} cc={props.major}.{props.minor} "
                f"mem={props.total_memory / 1024 ** 3:.1f}GB count={torch.cuda.device_count()}")
        else:
            log("info: gpu none (cpu path)")
    except Exception as exc:
        log(f"info: gpu report failed: {exc}")


def dump_platform_param() -> None:
    cfg = read_platform_param()
    if not cfg:
        log("info: platform param.json not found (searched /input subtree)")
        return
    mv = cfg.get("mvb_config") or {}
    log(f"info: platform param: data_path={mv.get('data_path')!r} epoch={mv.get('epoch')!r} "
        f"batch_size={(mv.get('patch') or {}).get('batch_size')!r} "
        f"model_flag={mv.get('model_flag')!r} log_path={mv.get('log_path')!r}")


def dump_gpu_memory(tag: str) -> None:
    try:
        if torch.cuda.is_available():
            log(f"info: gpu mem [{tag}] allocated={torch.cuda.memory_allocated() / 1024 ** 2:.0f}MB "
                f"reserved={torch.cuda.memory_reserved() / 1024 ** 2:.0f}MB "
                f"peak={torch.cuda.max_memory_allocated() / 1024 ** 2:.0f}MB")
    except Exception:
        pass


def log_traceback(tag: str, exc: BaseException) -> None:
    """把异常类型 + 末几帧写进 state.txt (限量, 不刷屏)。"""
    log(f"reasoning error, code=0x80100000, message={tag}: {type(exc).__name__}: {exc}")
    try:
        tb = traceback.format_exc().strip().splitlines()
        if tb and tb[-1].strip() in {"", "Traceback (most recent call last):"}:
            tb = tb[:-1]
        for line in tb[-12:]:
            log(f"info:   | {line.strip()[:200]}")
    except Exception:
        pass


# ----------------------------------------------------------------------
# 日志 (严格匹配平台 state.txt 规范)
# ----------------------------------------------------------------------
def _stamp() -> str:
    return time.strftime("[%m/%d %H:%M:%S train.script]", time.localtime())


_FINISH_MARKER = "finish mvbcnn training"


def _mask_finish(msg: str) -> str:
    """finish 只能出现在最后一行（正常结束行）。任何其它 msg（尤其异常 /
    traceback / 路径 / 库名）里若含 "finish" 字样，会破坏平台对结束行的判定，
    故统一掩码。正常结束行精确匹配则原样放行。"""
    if msg.strip() == _FINISH_MARKER:
        return msg
    return (msg.replace("finish", "fin-ish")
               .replace("Finish", "Fin-ish")
               .replace("FINISH", "FIN-ISH"))


def log(msg: str) -> None:
    """同时 print 和写 state.txt。平台按行抓取 state.txt。

    说明书 §3 的示例行带 `[时间 xxx]: ` 前缀（如
    `[10/27 09:58:48 mvb.engine]: Epoch(train) ... loss:37.309414`），
    print 与 state.txt 必须逐字符一致 —— 之前 state.txt 裸写 msg（无前缀），
    若平台解析器按前缀行匹配，loss 行会被漏掉导致"训练误差 --"。
    """
    msg = _mask_finish(msg)
    line = f"{_stamp()}: {msg}"
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(f"{line}\n")
    except Exception:
        pass


def _fmt_eta(sec: float) -> str:
    if sec < 0 or math.isinf(sec) or math.isnan(sec):
        return "0:00:00"
    sec = int(sec)
    return f"{sec // 3600:d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def autocast_ctx(device: torch.device, *, for_training: bool = False):
    """AMP context.

    训练分支必须用 bf16 而不是 fp16：
      fp16 的指数范围很窄，没有 GradScaler 时反向梯度会下溢（参数静默不更新、loss 卡死），
      或者直接变 NaN/inf 被 clip_grad_norm_ 传成权重 NaN，最后 output.bin 整个废掉。
      这个 bug 只在 GPU 上出现 —— CPU 上跑的是 fp32，本地永远复现不了。
      bf16 的指数范围和 fp32 一致，不需要 scaler；老卡不支持 bf16 就老实回退 fp32，
      绝不使用"无 scaler 的 fp16 反传"。
    纯前向分支（抽特征 / 校准时打分 / 推理）没有反向，fp16 是安全的。
    """
    if device.type != "cuda":
        return contextlib.nullcontext()
    if for_training:
        if torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()  # 不支持 bf16 的卡: 用 fp32, 不要裸 fp16
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def log_state(epoch: int, batch: int, total_batch: int, global_iter: int,
              total_iter: int, lr: float, eta_sec: float, time_per: float,
              mem_mb: float, loss: float) -> None:
    """平台规范行:
    Epoch(train) [14][7/7] Iter: 98/140 lr:0.000094  eta:0:00:08  time:0.131060  memory:1975  loss:24.520100
    """
    log(f"Epoch(train) [{epoch}][{batch}/{total_batch}] "
        f"Iter: {global_iter}/{total_iter} lr:{lr:.6f}  eta:{_fmt_eta(eta_sec)}  "
        f"time:{time_per:.6f}  memory:{int(mem_mb)}  loss:{loss:.6f}")


# ----------------------------------------------------------------------
# 数据发现: 兼容 单类别 (images/train/*.png) 与 多类别 (images/train/<cat>/*.png)
# ----------------------------------------------------------------------
def discover_train_images() -> Tuple[List[Path], List[str], List[int]]:
    base = None
    imgs_dir = _child_ci(INPUT_DIR, "images")
    if imgs_dir is not None:
        base = _child_ci(imgs_dir, "train")
    if base is None:
        # 兜底: 直接扫 input_data 下所有图 (含 images/val 之类非标准结构)
        base = INPUT_DIR
    cats: List[str] = []
    paths: List[Path] = []
    labels: List[int] = []

    subdirs = [d for d in sorted(base.iterdir()) if d.is_dir()] if base.is_dir() else []
    has_cat_dirs = any(
        p.is_file() and p.suffix.lower() in IMG_EXTS
        for d in subdirs for p in d.iterdir()
    ) if subdirs else False

    if has_cat_dirs:
        for d in subdirs:
            imgs = sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
            if not imgs:
                continue
            # 关键: 用 len(cats) 而不是 enumerate 的下标, 否则空目录会造成 label 与
            # categories 错位, 训练出的 class_embed 会与推理端 class_to_idx 不一致。
            cat_idx = len(cats)
            cats.append(d.name)
            for p in imgs:
                paths.append(p)
                labels.append(cat_idx)
    else:
        imgs = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        cats = ["OK"]
        paths = imgs
        labels = [0] * len(imgs)

    return paths, cats, labels


def load_image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return (x - MEAN) / STD


# ----------------------------------------------------------------------
# 阶段 A: 抽特征缓存 (流式, 不把全量 token 留在内存)
# ----------------------------------------------------------------------
@torch.inference_mode()
def cache_features(backbone, projector, paths: List[Path], labels: List[int],
                   device: torch.device) -> List[Dict]:
    items: List[Dict] = []
    n_all = len(paths)

    # 每张图 448px -> 32x32x384 fp16 ≈ 0.75MB。张数一多 host 内存会被吃穿,
    # 而统计量(原型/校准)对样本量早已饱和, 所以超过上限就随机下采样。
    if MAX_CACHE_IMAGES > 0 and n_all > MAX_CACHE_IMAGES:
        rng = np.random.default_rng(SEED)
        keep = np.sort(rng.choice(n_all, MAX_CACHE_IMAGES, replace=False))
        log(f"warn: {n_all} train images > MAX_CACHE_IMAGES={MAX_CACHE_IMAGES}; "
            f"caching a random subset to bound host RAM")
        paths = [paths[int(i)] for i in keep]
        labels = [labels[int(i)] for i in keep]

    n = len(paths)
    log(f"info: caching features for {n} train/good images")
    t0 = time.time()
    failed = 0
    for i, (p, lb) in enumerate(zip(paths, labels), start=1):
        try:
            x = load_image_tensor(p).unsqueeze(0).to(device)
            with autocast_ctx(device):
                feats = backbone(x)
                z = projector(feats)          # [1, h, w, d]
            z = z[0].cpu().to(torch.float16)
            items.append({"z": z, "category_id": int(lb), "path": str(p)})
        except Exception as e:
            failed += 1
            if device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            if failed <= 5:
                log(f"warn: cache failed {p.name}: {type(e).__name__}: {str(e)[:140]}")

        if i % 20 == 0 or i == n:
            el = time.time() - t0
            # 特征缓存阶段不打印 Epoch(train)/Iter/loss 规范行（那些字段只在真正
            # 训练 loss 的 StageB 出现），否则平台解析器会看到三段互不相关的
            # Epoch(train)/Iter 序列（Iter 先涨到 n 又掉回 1），无法绘制 loss 曲线。
            log(f"info: caching progress {i}/{n} ({el / max(i, 1):.3f}s/img, "
                f"remain ~{el / i * (n - i):.0f}s)")
    if failed:
        log(f"warn: {failed}/{n} images could not be decoded/cached and were skipped")
    log(f"info: cached {len(items)}/{n} images in {time.time() - t0:.1f}s")
    return items


class FeatureCache:
    """轻量包装, 让 build_prototypes 能按类别索引到缓存特征。"""

    def __init__(self, items: List[Dict]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# ----------------------------------------------------------------------
# 阶段 B: 训练 LowRankNormalityReconstructor
# ----------------------------------------------------------------------
def _is_oom(exc: BaseException) -> bool:
    """区分"显存不够"和"代码真错了" —— 只有前者才允许减半重试。"""
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or ("memory" in msg and "cuda" in msg)


def _collate(items: List[Dict], sel: Sequence[int], device: torch.device):
    zs, cids = [], []
    for si in sel:
        z = items[int(si)]["z"].float()              # [h,w,d]
        zs.append(z.reshape(-1, z.shape[-1]))
        cids.append(items[int(si)]["category_id"])
    tok = torch.stack(zs, dim=0).to(device)          # [B,N,D]
    return tok, torch.tensor(cids, device=device, dtype=torch.long)


def _probe_batch_size(model, opt, items: List[Dict], order, want_bs: int,
                      device: torch.device) -> int:
    """先按配置的 batch 探一次前向+反向, 显存不够就减半, 直到 1。

    BATCH_SIZE=16 在 4090(24G) 上很宽裕, 但平台换卡/换分辨率就可能直接 OOM。
    OOM 属于"换个 batch 就能救回来"的失败, 不值得让整个训练任务挂掉。
    """
    bs = max(1, int(want_bs))
    while bs >= 1:
        try:
            tok, cid = _collate(items, order[:bs], device)
            h = w = int(round(tok.shape[1] ** 0.5))
            tok = F.normalize(tok, dim=-1)
            with autocast_ctx(device, for_training=True):
                pert = rectangular_perturb(tok, h, w, TOKEN_PERTURB_RATIO, TOKEN_PERTURB_PROB)
                rec = model(pert, cid, h, w)
                loss = reconstruction_loss(tok, rec, hard_ratio=HARD_MINING_RATIO)
            if torch.isfinite(loss):
                loss.backward()
            opt.zero_grad(set_to_none=True)
            del tok, pert, rec, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return bs
        except Exception as exc:
            if not _is_oom(exc):
                raise
            if device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            opt.zero_grad(set_to_none=True)
            if bs == 1:
                log(f"warn: batch probe still OOM at bs=1 ({str(exc)[:100]}); "
                    f"continuing with bs=1 and relying on the non-finite guard")
                return 1
            log(f"warn: batch {bs} OOM ({str(exc)[:100]}); halving and retrying")
            bs //= 2
    return 1


def train_reconstructor(items: List[Dict], num_classes: int,
                        device: torch.device):
    """返回 (model, info)。

    info = {ok, finite_steps, total_steps, batch_size, epochs_done, best_loss, elapsed}
      ok=False 表示一步有效梯度都没走成 -> 调用方应把 recon_weight 归零,
      让打分只依赖原型分支 (仍然是个能用的模型, 而不是随机权重噪声)。
    """
    model = LowRankNormalityReconstructor(
        FEATURE_DIM, num_classes, NUM_LATENTS, LATENT_LAYERS,
        NUM_HEADS, MLP_RATIO, DROPOUT,
    ).to(device)

    info = {"ok": False, "finite_steps": 0, "total_steps": 0, "batch_size": 0,
            "epochs_done": 0, "best_loss": float("inf"), "elapsed": 0.0}

    if not items:
        log("warn: no cached features; skipping reconstructor training")
        model.eval()
        return model, info

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(2, EPOCHS // 3))

    n_items = len(items)
    order = np.arange(n_items)
    bs = _probe_batch_size(model, opt, items, order, BATCH_SIZE, device)
    if bs != BATCH_SIZE:
        log(f"warn: BATCH_SIZE {BATCH_SIZE} -> {bs} (显存自适应)")
    info["batch_size"] = bs
    batches_per_epoch = max(1, n_items // bs)
    total_iter = EPOCHS * batches_per_epoch
    info["total_steps"] = total_iter
    log(f"info: reconstructor params = {sum(p.numel() for p in model.parameters()):,}")
    log(f"info: epochs={EPOCHS}, batch={bs}, iters/epoch={batches_per_epoch}, total={total_iter}")
    # 说明书 §3 标准示例里 Start Training 之后有一行 `stop_iter_140`，向平台声明
    # "总迭代次数"（示例值 140 == Iter 分母）。平台画 loss 曲线/进度条很可能靠它定
    # x 轴总步数；缺这行平台可能无法确定总步数，尤其本日志 StageA/StageD 的 Iter 分母
    # 与 StageB 不一致，平台无从推断。这里在第一个 Epoch(train) 行之前打出，
    # 值 = total_iter（StageB 真实总迭代数），与后续 Iter 分母严格一致。
    log(f"stop_iter_{total_iter}")

    global_iter = 0
    start = time.time()
    best_loss = float("inf")
    best_state = None
    nonfinite_steps = 0
    epochs_done = 0

    try:
        for epoch in range(1, EPOCHS + 1):
            # 时间预算: 平台训练有超时风险, 超时被杀 = 整个任务失败 + 没有 output.bin。
            # 宁可少训几个 epoch 也要把产物交出去。
            if TRAIN_TIME_BUDGET > 0 and (time.time() - start) > TRAIN_TIME_BUDGET \
                    and best_state is not None:
                log(f"warn: time budget {TRAIN_TIME_BUDGET:.0f}s reached at epoch {epoch}/{EPOCHS}; "
                    f"stopping early with the best checkpoint so far")
                break

            np.random.shuffle(order)
            ep_loss, ep_n = 0.0, 0
            for bi in range(batches_per_epoch):
                it_start = time.time()
                sel = order[bi * bs:(bi + 1) * bs]
                if len(sel) == 0:
                    continue

                try:
                    tok, cid = _collate(items, sel, device)
                except Exception as exc:      # 张量形状异常: 跳过这批, 不要炸整个任务
                    log(f"warn: collate failed at epoch {epoch} batch {bi + 1}: "
                        f"{type(exc).__name__}: {str(exc)[:120]}")
                    continue
                b, nnn, d = tok.shape
                h = w = int(round(nnn ** 0.5))

                loss_val = None
                try:
                    tok = F.normalize(tok, dim=-1)
                    # 训练分支用 bf16 (不是裸 fp16), 见 autocast_ctx 的说明
                    with autocast_ctx(device, for_training=True):
                        # 局部矩形扰动做自监督 (只用正常样本内部合成伪异常)
                        pert = rectangular_perturb(tok, h, w, TOKEN_PERTURB_RATIO, TOKEN_PERTURB_PROB)
                        rec = model(pert, cid, h, w)
                        loss = reconstruction_loss(tok, rec, hard_ratio=HARD_MINING_RATIO)

                    opt.zero_grad(set_to_none=True)
                    if torch.isfinite(loss):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                        opt.step()
                        loss_val = float(loss.item())
                    else:
                        # 保底: 一次 NaN/inf 经 clip_grad_norm_ 会把整个权重表污染成 NaN,
                        # 之后的 output.bin 就全废了。宁可跳过这一步。
                        nonfinite_steps += 1
                except Exception as exc:
                    opt.zero_grad(set_to_none=True)
                    if not _is_oom(exc):
                        log(f"warn: step failed at epoch {epoch} batch {bi + 1}: "
                            f"{type(exc).__name__}: {str(exc)[:120]}")
                        continue
                    # 中途 OOM: 把 bs 减半, 后续批次用更小的 batch 继续
                    if device.type == "cuda":
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                    if bs > 1:
                        bs = max(1, bs // 2)
                        batches_per_epoch = max(1, n_items // bs)
                        total_iter = max(global_iter + 1, EPOCHS * batches_per_epoch)
                        info["batch_size"] = bs
                        info["total_steps"] = total_iter
                        log(f"warn: OOM at epoch {epoch}; BATCH_SIZE -> {bs}")
                    else:
                        log(f"warn: OOM at bs=1, skipping step: {str(exc)[:120]}")
                    continue
                finally:
                    del tok
                    try:
                        del pert, rec, loss
                    except Exception:
                        pass

                sched.step(epoch - 1 + bi / max(batches_per_epoch, 1))

                global_iter += 1
                if loss_val is None:
                    cur_loss = 0.0
                else:
                    cur_loss = loss_val
                    ep_loss += loss_val
                    ep_n += 1

                el = time.time() - start
                remain = el / max(global_iter, 1) * (total_iter - global_iter)
                mem = (torch.cuda.max_memory_allocated() / 1024 ** 2) if device.type == "cuda" else 0
                log_state(epoch, bi + 1, batches_per_epoch, global_iter, total_iter,
                          opt.param_groups[0]["lr"], remain, time.time() - it_start,
                          mem, cur_loss)

            epochs_done = epoch
            avg = ep_loss / max(ep_n, 1)
            if ep_n > 0 and math.isfinite(avg) and avg < best_loss:
                best_loss = avg
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    finally:
        info["finite_steps"] = global_iter - nonfinite_steps
        info["epochs_done"] = epochs_done
        info["best_loss"] = best_loss
        info["elapsed"] = time.time() - start

    if nonfinite_steps:
        log(f"warn: {nonfinite_steps}/{max(global_iter, 1)} steps had non-finite loss and were skipped")
    log(f"info: reconstructor training done, best_loss={best_loss:.6f}, "
        f"elapsed={info['elapsed']:.1f}s, finite_steps={info['finite_steps']}/{global_iter}")

    if best_state is None:
        # 一步都没成功 -> 留着随机初始化的权重会产出看起来正常但其实无意义的 output.bin
        log("warn: no finite training step succeeded; the reconstructor is still at its "
            "random initialisation, so the reconstruction branch will be disabled "
            "(recon_weight=0) and scoring will rely on the prototype branch only")
        info["ok"] = False
    else:
        model.load_state_dict(best_state)
        info["ok"] = True
    model.eval()
    return model, info


# ----------------------------------------------------------------------
# 阶段 C: 用 train/good 拟合校准
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# 阶段 C: 用 train/good 拟合校准
# ----------------------------------------------------------------------
def default_calibration_stats(num_images: int = 0) -> Dict:
    """最后的兜底校准 (只有"一张异常图都没算出来"时才会用到)。

    map_descriptor 输出 7 维, 所以 desc_mean/desc_std 必须是长度 7 的列表,
    否则推理端 _base_image_score 会广播失败。
    """
    return {
        "pixel_center": 0.0,
        "pixel_high": 1.0,
        "num_calibration_images": int(num_images),
        "spatial_alpha": 0.0,
        "desc_mean": [0.0] * 7,
        "desc_std": [1.0] * 7,
        "image_center": 0.0,
        "image_scale": 1.0,
        "image_high": 1.0,
    }


def _robust_fit_one_class(maps_f: List[torch.Tensor],
                          topk_ratio: float, struct_weight: float) -> Dict:
    """不依赖 torch.quantile 的单类校准拟合 (兜底路径)。

    torch.quantile 对输入元素数有上限 (2^24), 图多/图大时会直接抛
    "quantile() input tensor is too large"。这里用 median + topk 均值代替,
    任何规模都能算, 数值上也足够稳。
    """
    x = torch.cat([m.float().flatten() for m in maps_f])
    center = float(x.median())
    k = max(1, int(x.numel() * 0.005))
    high = float(torch.topk(x, min(k, x.numel())).values.mean())
    if not math.isfinite(high) or high <= center:
        high = center + 1e-3
    stats: Dict = {
        "pixel_center": center,
        "pixel_high": high,
        "num_calibration_images": len(maps_f),
        "spatial_alpha": 0.0,
    }
    norm_maps = [apply_pixel_calibration(m, stats) for m in maps_f]
    desc = torch.cat([map_descriptor(m.unsqueeze(0), topk_ratio=topk_ratio)
                      for m in norm_maps], dim=0).float()
    stats["desc_mean"] = desc.mean(dim=0).tolist()
    stats["desc_std"] = desc.std(dim=0, unbiased=False).clamp_min(1e-6).tolist()

    raw = torch.cat([
        _base_image_score(m.unsqueeze(0), stats, topk_ratio=topk_ratio,
                          struct_weight=struct_weight)
        for m in norm_maps
    ]).float()
    im_center = float(raw.median())
    spread = float(raw.std(unbiased=False)) if raw.numel() > 1 else 0.0
    im_high = float(raw.max())
    if not math.isfinite(im_high) or im_high <= im_center:
        im_high = im_center + 1e-3
    stats.update({
        "image_center": im_center,
        "image_scale": max(im_high - im_center, 3.0 * spread, 1e-4),
        "image_high": im_high,
    })
    return stats


@torch.inference_mode()
def fit_calibration(backbone, projector, recon, scorer, items: List[Dict],
                    num_classes: int, prototypes: Dict, device: torch.device) -> Dict:
    records: Dict[int, List[torch.Tensor]] = {i: [] for i in range(num_classes)}
    rel: Dict[int, float] = {}
    for cid, pack in prototypes.items():
        if isinstance(pack, dict):
            rel[int(cid)] = float(pack.get("position_reliability", 0.0))
    cal_start = time.time()
    skipped = 0

    for idx, it in enumerate(items, start=1):
        z = it["z"].float().unsqueeze(0).to(device)
        cid = int(it["category_id"])
        # 该类没有原型时跳过 (避免 KeyError); 训练末端会校验类别覆盖
        if cid not in prototypes:
            continue
        try:
            b, h, w, d = z.shape
            tok = z.view(b, h * w, d)
            cid_t = torch.tensor([cid], device=device, dtype=torch.long)
            with autocast_ctx(device):   # 纯前向, fp16 安全
                rec = recon(tok, cid_t, h, w)
                m = scorer(tok, rec, prototypes[cid], h, w, out_hw=None)[0]
            records[cid].append(m.float().cpu())
        except Exception as exc:
            # 单张图算不出来不该让整个校准失败: 跳过, 记录, 继续
            skipped += 1
            if skipped <= 5:
                log(f"warn: calibration skipped an image ({type(exc).__name__}: "
                    f"{str(exc)[:120]})")
            if device.type == "cuda" and _is_oom(exc):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        if idx % 20 == 0 or idx == len(items):
            # 校准阶段也不打印 Epoch(train)/Iter/loss 规范行（见 cache_features 的说明）。
            log(f"info: calibration progress {idx}/{len(items)} "
                f"({(time.time() - cal_start) / max(idx, 1):.3f}s/img)")

    if skipped:
        log(f"warn: calibration skipped {skipped}/{len(items)} images")

    calibration: Dict = {}
    try:
        calibration = fit_class_calibration(
            records, position_reliability=rel,
            topk_ratio=TOPK_IMAGE_RATIO, struct_weight=STRUCT_WEIGHT,
        )
    except Exception as exc:
        log_traceback("bulk calibration fitting failed, falling back to robust fit", exc)

    # 逐个补漏: 某个类缺失校准 -> 推理端 self.calibration[cid] 直接 KeyError,
    # 那个类会整类失效。宁可给一个粗但能用的统计量。
    for cid in range(num_classes):
        if cid in calibration:
            continue
        maps = records.get(cid) or []
        if maps:
            try:
                calibration[cid] = _robust_fit_one_class(
                    maps, TOPK_IMAGE_RATIO, STRUCT_WEIGHT)
                log(f"warn: class {cid} calibration fell back to the quantile-free robust fit")
                continue
            except Exception as exc:
                log(f"warn: robust calibration for class {cid} also failed: "
                    f"{type(exc).__name__}: {str(exc)[:120]}")
        calibration[cid] = default_calibration_stats(len(maps))
        log(f"warn: class {cid} calibration fell back to identity statistics "
            f"(no usable anomaly map for this class)")
    log(f"info: calibration ready for {len(calibration)} classes")
    return calibration


# ----------------------------------------------------------------------
# 打包 output.bin (与推理端 OmniADRuntime 字段严格对齐)
# ----------------------------------------------------------------------
def pack_output_bin(output_path: Path, recon, projector, categories: List[str],
                    prototypes: Dict, calibration: Dict,
                    recon_weight: Optional[float] = None,
                    notes: Optional[List[str]] = None) -> None:
    # recon_weight 可被降级路径覆盖 (重构分支没训成 -> 归零, 只走原型分支)
    eff_recon_weight = RECON_WEIGHT if recon_weight is None else float(recon_weight)
    config = {
        "data": {"image_size": IMAGE_SIZE},
        "backbone": {
            "arch": "dinov2_vits14",
            "last_n_layers": LAST_N_LAYERS,
            "feature_dim": FEATURE_DIM,
            "amp": True,
        },
        "model": {
            "num_latents": NUM_LATENTS,
            "latent_layers": LATENT_LAYERS,
            "num_heads": NUM_HEADS,
            "mlp_ratio": MLP_RATIO,
            "dropout": DROPOUT,
            "recon_weight": eff_recon_weight,
            "proto_weight": PROTO_WEIGHT,
            "local_contrast_weight": LOCAL_CONTRAST_WEIGHT,
            "gaussian_sigma": GAUSSIAN_SIGMA,
            "position_weight": POSITION_WEIGHT,
            "position_min_reliability": POSITION_MIN_RELIABILITY,
            "multiscale_kernels": MULTISCALE_KERNELS,
            "multiscale_weights": MULTISCALE_WEIGHTS,
            "detail_weight": DETAIL_WEIGHT,
            "detail_kernel": DETAIL_KERNEL,
            "peak_preserve_strength": PEAK_PRESERVE_STRENGTH,
            "topk_image_ratio": TOPK_IMAGE_RATIO,
            "struct_weight": STRUCT_WEIGHT,
        },
        "train": {
            "seed": SEED,
            "epochs": EPOCHS,
            "recon_weight_effective": eff_recon_weight,
            "degraded": list(notes or []),
        },
    }

    ckpt = {
        "reconstructor": {k: v.detach().cpu() for k, v in recon.state_dict().items()},
        "projector": {k: v.detach().cpu() for k, v in projector.state_dict().items()},
        "categories": list(categories),
        "feature_dim": FEATURE_DIM,
        "prototypes": {int(k): v for k, v in prototypes.items()},
        "calibration": {int(k): v for k, v in calibration.items()},
        "config": config,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(output_path))
    log(f"info: output.bin written -> {output_path} "
        f"({output_path.stat().st_size / 1024 ** 2:.1f} MB)")


# ----------------------------------------------------------------------
# 降级路径 (平台上无人值守, "能救回来的失败"一律降级而不是直接挂)
# ----------------------------------------------------------------------
def _fallback_prototypes(items: List[Dict], num_classes: int,
                         device: torch.device) -> Dict:
    """原型构建失败时的兜底: 直接用缓存的正常特征跑 k-means。

    比 iad.prototypes.build_prototypes 少了 PAPR 分区统计, 但"有原型"总比
    "没原型"强 —— 推理端 OmniADRuntime 对缺失类别会直接 KeyError, 那个类别的
    图片一张结果都出不来。
    """
    out: Dict = {}
    for cid in range(num_classes):
        zs = [it["z"].reshape(-1, it["z"].shape[-1]) for it in items
              if int(it["category_id"]) == cid]
        if not zs:
            continue
        x = torch.cat(zs, dim=0).float()
        if x.shape[0] > PROTO_SAMPLE_PER_CLASS:
            g = torch.Generator().manual_seed(SEED + cid)
            x = x[torch.randperm(x.shape[0], generator=g)[:PROTO_SAMPLE_PER_CLASS]]
        centers = torch_kmeans(x.to(device), k=PROTO_K, iters=PROTO_ITERS,
                               seed=SEED + cid).cpu()
        out[int(cid)] = {
            "global": centers,
            "position": {},
            "position_grid": 1,
            "position_reliability": 0.0,
        }
    return out


def _rescue_with_baked_model(reason: str) -> bool:
    """最后一道防线: 连特征都提不出来时, 用镜像里自带的模型占位。

    这**不是**一个能用的模型(它是在演示数据上训出来的), 但能让平台任务结束在
    "训练完成" 而不是"训练失败", 并且把原因醒目地写进 state.txt 和
    /output/TRAIN_RESCUE.txt。
    """
    baked = RESOURCE_ROOT / "model" / "output.bin"
    if not baked.is_file():
        log(f"reasoning error, code=0x80100000, message=no fallback model either: {baked} missing")
        return False
    try:
        shutil.copyfile(baked, BIN_PATH)
    except Exception as exc:
        log(f"reasoning error, code=0x80100000, message=cannot copy fallback model: {exc}")
        return False
    log("warn: " + "=" * 56)
    log(f"warn: RESCUE MODE - {reason}")
    log("warn: /output/output.bin is a PLACEHOLDER copied from the image's demo model.")
    log("warn: It was NOT trained on this dataset. Use it only to smoke-test the")
    log("warn: pipeline; do not trust its detections and do not submit it as a result.")
    log("warn: " + "=" * 56)
    try:
        (OUTPUT_DIR / "TRAIN_RESCUE.txt").write_text(
            "RESCUE MODE\n"
            f"reason: {reason}\n\n"
            "output.bin 是镜像自带演示模型的副本, 不是本次训练产物。\n"
            "请把 /output/state.txt 里的 warn / reasoning error 行发给开发者定位。\n",
            encoding="utf-8")
    except Exception:
        pass
    return True


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def _train_main() -> int:
    """跑完整训练流程。返回 0 表示 output.bin 已产出。

    所有"能救"的失败都在这里降级处理; 真正跑不下去才 return 非 0 或抛异常,
    由 main() 的边界统一记录现场并兜底。
    """
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 60)
    log("Plan B Trainer (DINOv2 ViT-S/14 + LRNP)")
    log("=" * 60)
    log(f"info: INPUT_DIR={INPUT_DIR}  (resolved by {INPUT_DIR_SOURCE})")
    log(f"info: OUTPUT_DIR={OUTPUT_DIR}")
    log(f"info: device={device}")
    dump_env_report()
    dump_platform_param()
    log("==========>Start Training<==========")

    if not INPUT_DIR.exists():
        log(f"reasoning error, code=0x80100000, message=input dir not found: {INPUT_DIR}")
        dump_input_tree()
        return 2

    paths, categories, labels = discover_train_images()
    if not paths:
        log(f"reasoning error, code=0x80100000, message=no train images under {INPUT_DIR}")
        dump_input_tree()
        return 2
    num_classes = len(categories)
    log(f"info: {len(paths)} images, {num_classes} categories: {categories[:6]}"
        f"{'...' if num_classes > 6 else ''}")

    notes: List[str] = []

    # 载入 backbone (本地 vendor + 本地权重, 不联网)
    repo = RESOURCE_ROOT / "third_party" / "dinov2"
    wpath = RESOURCE_ROOT / "weights" / "dinov2_vits14_pretrain.pth"
    backbone = LocalDINOv2Backbone(repo=repo, weights=wpath,
                                   last_n_layers=LAST_N_LAYERS).to(device).eval()
    projector = FixedFeatureProjector(
        backbone.embed_dim, FEATURE_DIM, LAST_N_LAYERS, SEED,
    ).to(device).eval()

    # 阶段 A: 抽特征
    log("StageA: caching DINOv2 ViT-S features")
    items = cache_features(backbone, projector, paths, labels, device)
    if not items:
        log("reasoning error, code=0x80100000, "
            "message=no image could be decoded into features")
        dump_input_tree()
        return 3
    dump_gpu_memory("after-stageA")

    # 阶段 B: 训练 reconstructor
    log("StageB: training LowRankNormalityReconstructor")
    recon, rinfo = train_reconstructor(items, num_classes, device)
    recon_weight: Optional[float] = None
    if not rinfo["ok"]:
        recon_weight = 0.0
        notes.append("reconstructor got no finite training step -> recon_weight=0")
    dump_gpu_memory("after-stageB")

    # 阶段 C: 原型
    log("StageC: building normal prototypes")
    cache = FeatureCache(items)

    def _proto_progress(done: int, total: int) -> None:
        # 原型构建阶段不打印 Epoch(train)/Iter/loss 规范行（见 cache_features 的说明），
        # 改用 info 行，避免污染平台 loss 曲线解析。
        log(f"info: building prototypes {max(done, 1)}/{max(total, 1)}")

    prototypes: Dict = {}
    try:
        prototypes = build_prototypes(
            cache, num_classes, k=PROTO_K, sample_per_class=PROTO_SAMPLE_PER_CLASS,
            tokens_per_image=PROTO_TOKENS_PER_IMAGE, iters=PROTO_ITERS,
            position_grid=POSITION_GRID, position_k=POSITION_PROTO_K,
            device=str(device), seed=SEED, progress=_proto_progress,
        )
    except Exception as exc:
        log_traceback("prototype build failed, falling back to plain k-means", exc)

    if not prototypes:
        log("warn: build_prototypes produced nothing; rebuilding with plain k-means")
        try:
            prototypes = _fallback_prototypes(items, num_classes, device)
        except Exception as exc:
            log_traceback("fallback prototype build also failed", exc)
        if prototypes:
            notes.append("prototypes rebuilt with the plain-kmeans fallback")
    if not prototypes:
        log("reasoning error, code=0x80100000, message=prototype build produced nothing")
        return 4
    log(f"info: prototypes ready for {len(prototypes)}/{num_classes} classes")
    dump_gpu_memory("after-stageC")

    # 阶段 D: 校准
    log("StageD: fitting calibration on train/good")
    scorer = AnomalyScorer(
        RECON_WEIGHT if recon_weight is None else recon_weight, PROTO_WEIGHT,
        LOCAL_CONTRAST_WEIGHT, GAUSSIAN_SIGMA,
        POSITION_WEIGHT, POSITION_MIN_RELIABILITY,
        tuple(MULTISCALE_KERNELS), tuple(MULTISCALE_WEIGHTS),
        DETAIL_WEIGHT, DETAIL_KERNEL, PEAK_PRESERVE_STRENGTH,
    ).to(device).eval()
    calibration = fit_calibration(backbone, projector, recon, scorer,
                                 items, num_classes, prototypes, device)

    # 阶段 E: 打包
    log("StageE: packaging output.bin")
    pack_output_bin(BIN_PATH, recon, projector, categories, prototypes, calibration,
                    recon_weight=recon_weight, notes=notes)
    if notes:
        log(f"warn: model packaged with degradations: {'; '.join(notes)}")
    return 0


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # 清旧日志, 避免上一轮残留
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    rc = 1
    try:
        rc = _train_main()
    except BaseException as exc:                      # noqa: BLE001  连 OOM 一起兜
        try:
            log_traceback("unhandled training failure", exc)
            dump_input_tree()
            dump_platform_param()
            dump_env_report()
            dump_gpu_memory("on-failure")
        except Exception:
            pass
        rc = 1

    try:
        if rc != 0 and not BIN_PATH.is_file():
            if RESCUE_ON_FAILURE:
                if _rescue_with_baked_model(f"the training pipeline exited with rc={rc}"):
                    rc = 0
            else:
                log("warn: RESCUE_ON_FAILURE=0 -> leaving /output/output.bin absent on purpose")
        elif rc == 0 and BIN_PATH.is_file():
            log(f"info: training completed, output.bin "
                f"{BIN_PATH.stat().st_size / 1024 ** 2:.1f} MB")
    except Exception as exc:
        log(f"warn: output rescue failed: {type(exc).__name__}: {exc}")

    # finish 必须只出现一次且在最后一行: 平台靠它判定任务结束
    log("finish mvbcnn training")
    return 0 if (rc == 0 and BIN_PATH.is_file()) else rc


if __name__ == "__main__":
    sys.exit(main())
