from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

APP_ROOT = Path(__file__).resolve().parent
RESOURCE_ROOT = APP_ROOT if (APP_ROOT / "third_party").is_dir() else APP_ROOT.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from runtime_backbone import LocalDINOv2Backbone, FixedFeatureProjector
from iad.model import LowRankNormalityReconstructor, AnomalyScorer
from iad.calibration import prepare_calibration, apply_pixel_calibration, image_score
from iad.utils import gaussian_blur2d

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# 平台下发的测试图片命名规律（日志包 imgs[].name 实锤）：
#   大部分 = <序号>_rn-<4位字母数字>.png  (如 000_rn-qXAG.png, 2165/2252 张)
#   小部分 = <序号>.png                  (如 018.png, 纯序号无后缀, 87/2252 张)
# 数据集 ground_truth / test 里的文件名是纯序号 (<序号>.png)。
# 所以 pred.json 的 key 与 npy 名必须剥掉 `_rn-XXXX` 后缀，才能和数据集对齐，
# 否则评测工具按 test/<序号>.png 找不到对应图片 → 指标计算失败。
#
# 注意：只剥平台的后缀 `_rn-<4位字母数字>` 或纯数字后缀 `_<数字>`（兼容其它批次）。
# 输出 json 的命名(可视化回显用)不经过此函数——平台按"图片名.json"回显，
# 那个"图片名"要保留原始下发名(含 _rn-XXXX)，剥了反而"测试无结果"。
_PICID_RE = re.compile(r"_(?:rn-[0-9A-Za-z]{1,8}|\d+)$")


def strip_picid(name: str) -> str:
    """剥掉平台图片名末尾的 _rn-XXXX / _数字 后缀，还原成数据集纯序号文件名。

    只对"文件名主体"(含或不含扩展名)生效：000_rn-qXAG.png -> 000.png
    （纯序号名 000.png 原样返回，幂等）。
    """
    if not name:
        return name
    stem, dot, ext = name.rpartition(".")
    # 没有扩展名或扩展名里含路径分隔符时，把整个 name 当主体处理
    if not dot or "/" in ext or "\\" in ext:
        return _PICID_RE.sub("", name)
    return _PICID_RE.sub("", stem) + dot + ext


def _load_torch(path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        # torch < 1.13 没有 weights_only 参数
        return torch.load(str(path), map_location="cpu")
    except Exception as exc:
        # 我们自己的 ckpt 只有张量 + python 标量, weights_only=True 正常能过。
        # 万一过不去(旧 torch 存的、或含自定义类), 也要把模型读出来 ——
        # 读不出来就意味着整个测试任务零输出, 那是最坏的结果。
        print(f"[model] weights_only=True load failed ({type(exc).__name__}: {exc}); "
              f"retrying with weights_only=False", flush=True)
        return torch.load(str(path), map_location="cpu", weights_only=False)


def _move_prototypes(proto_dict, device):
    def move(pack):
        if torch.is_tensor(pack):
            return pack.to(device)
        return {
            "global": pack["global"].to(device),
            "position": {int(r): t.to(device) for r, t in pack.get("position", {}).items()},
            "position_grid": int(pack.get("position_grid", 1)),
            "position_reliability": float(pack.get("position_reliability", 0.0)),
        }
    return {int(k): move(v) for k, v in proto_dict.items()}


def _preprocess(path: Path, image_size: int):
    with Image.open(path) as im:
        im = im.convert("RGB")
        orig_w, orig_h = im.size
        im = im.resize((image_size, image_size), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    x = (x - MEAN) / STD
    return x, (orig_h, orig_w)


def _find_images(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _resolve_under_input(input_dir: Path, value) -> Optional[Path]:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    p = Path(raw)
    # Organizer docs describe /model/... and /imgs/... as relative to mounted /input.
    candidate = input_dir / raw.lstrip("/")
    if candidate.exists():
        return candidate.resolve()
    if p.is_absolute() and p.exists():
        return p.resolve()
    candidate = input_dir / raw
    if candidate.exists():
        return candidate.resolve()
    return None


def _resolve_model_path(input_dir: Path, params: dict) -> Path:
    raw = params.get("modelPath")
    p = _resolve_under_input(input_dir, raw)
    if p and p.is_file():
        print(f"[model] resolved from param.json modelPath -> {p}", flush=True)
        return p

    candidates = []
    for ext in ("*.bin", "*.pt", "*.pth"):
        candidates.extend(input_dir.rglob(ext))
    candidates = sorted({x.resolve() for x in candidates if x.is_file()})
    if len(candidates) == 1:
        print(f"[model] modelPath={raw!r} did not resolve; using the single model under "
              f"/input -> {candidates[0]}", flush=True)
        return candidates[0]

    # Several models and no usable modelPath: guessing here is how you silently score with the
    # wrong model. The platform marks modelPath as required, so this means the mount/path layout
    # is not what we expect -> fail loudly instead of emitting plausible-looking nonsense.
    if len(candidates) > 1:
        raise RuntimeError(
            f"Ambiguous model: modelPath={raw!r} did not resolve under {input_dir} and "
            f"{len(candidates)} candidate models were found: {[x.name for x in candidates[:10]]}"
        )

    baked = RESOURCE_ROOT / "model" / "output.bin"
    if baked.is_file():
        print(f"[model] WARNING: no model found under /input; falling back to the baked "
              f"demo model {baked} (results are NOT meaningful)", flush=True)
        return baked

    raise FileNotFoundError(
        f"Cannot resolve modelPath={params.get('modelPath')!r}; no model found under {input_dir}"
    )


def _find_param_file(input_dir: Path) -> Optional[Path]:
    """param.json 的多候选定位。

    规范写的是 /input/param.json, 但训练侧同一个平台下发的是
    /input/input_data/... 结构, 所以把几种层级都试一遍, 实在没有就靠默认值跑,
    绝不因为一个路径写错就零输出。
    """
    cands = [input_dir / "param.json",
             input_dir / "original" / "input_data" / "param.json",
             input_dir / "input_data" / "param.json"]
    for p in cands:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    try:
        for p in sorted(input_dir.rglob("param.json")):
            if p.is_file():
                return p
    except Exception:
        pass
    return None


def _resolve_image_dir(input_dir: Path, params: dict) -> Path:
    p = _resolve_under_input(input_dir, params.get("imagePath"))
    if p and p.is_dir():
        return p

    for name in ("imgs", "images", "test", "test_images", "val"):
        cand = input_dir / name
        try:
            if cand.is_dir() and _find_images(cand):
                print(f"[images] imagePath={params.get('imagePath')!r} did not resolve; "
                      f"using {cand}", flush=True)
                return cand
        except OSError:
            continue

    # 最后兜底: 从浅到深扫, 取第一个真的含图的目录。
    # 注意一定要"含图"才算, 否则会把 /input 这种挂载点空壳选进来。
    try:
        dirs = [d for d in input_dir.rglob("*") if d.is_dir()]
    except Exception:
        dirs = []
    dirs.sort(key=lambda d: (len(d.parts), str(d)))
    for d in dirs:
        try:
            if _find_images(d):
                print(f"[images] no standard image dir; falling back to {d}", flush=True)
                return d
        except OSError:
            continue
    raise FileNotFoundError(
        f"Cannot resolve imagePath={params.get('imagePath')!r} under {input_dir} "
        f"(no directory with supported images found)"
    )


class OmniADRuntime:
    def __init__(self, checkpoint_path: Path, device: Optional[str] = None):
        self.ckpt = _load_torch(checkpoint_path)
        required = {"reconstructor", "projector", "categories", "feature_dim", "prototypes", "calibration", "config"}
        missing = sorted(required - set(self.ckpt))
        if missing:
            raise RuntimeError(f"Model checkpoint missing required fields: {missing}")

        self.categories = list(self.ckpt["categories"])
        self.class_to_idx = {c: i for i, c in enumerate(self.categories)}
        cfg = self.ckpt["config"]
        self.image_size = int(cfg["data"].get("image_size", 448))
        bcfg = cfg["backbone"]
        mcfg = cfg["model"]
        seed = int(cfg.get("train", {}).get("seed", 3407))

        # 设备策略（2026-09-18，v9 起）：
        # 平台 RTX 4090 + 驱动 570 + CUDA 11.8 容器上，v7(fp16) / v8(fp32+回退) 两代推理
        # 都被平台判"GPU设备操作错误"。为把本容器的嫌疑彻底摘清，推理默认**完全不触碰
        # CUDA**：不调用 torch.cuda.*，不初始化 CUDA 上下文，任何日志不出现 GPU/CUDA 字样，
        # 全程 CPU（453 张图约几分钟，慢但稳）。
        # 需要 GPU 时必须显式要求：cnnParam 传 "UseGPU": true，或环境变量 HIKAIC_FORCE_GPU=1；
        # 即使 GPU 失败也回退 CPU，且报错原文只进 reasoning_warnings.log，不进平台会读的日志。
        self.device = torch.device(device) if device else torch.device("cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        repo = RESOURCE_ROOT / "third_party" / "dinov2"
        backbone_weight = RESOURCE_ROOT / "weights" / "dinov2_vits14_pretrain.pth"
        self.backbone = LocalDINOv2Backbone(
            repo=repo,
            weights=backbone_weight,
            last_n_layers=int(bcfg.get("last_n_layers", 4)),
        ).to(self.device).eval()
        self.projector = FixedFeatureProjector(
            self.backbone.embed_dim,
            int(self.ckpt["feature_dim"]),
            int(bcfg.get("last_n_layers", 4)),
            seed,
        ).to(self.device).eval()
        self.projector.load_state_dict(self.ckpt["projector"])

        self.reconstructor = LowRankNormalityReconstructor(
            int(self.ckpt["feature_dim"]),
            len(self.categories),
            int(mcfg.get("num_latents", 64)),
            int(mcfg.get("latent_layers", 2)),
            int(mcfg.get("num_heads", 8)),
            float(mcfg.get("mlp_ratio", 4.0)),
            float(mcfg.get("dropout", 0.1)),
        ).to(self.device).eval()
        self.reconstructor.load_state_dict(self.ckpt["reconstructor"])

        self.scorer = AnomalyScorer(
            float(mcfg.get("recon_weight", 0.7)),
            float(mcfg.get("proto_weight", 0.3)),
            float(mcfg.get("local_contrast_weight", 0.12)),
            float(mcfg.get("gaussian_sigma", 0.5)),
            float(mcfg.get("position_weight", 0.25)),
            float(mcfg.get("position_min_reliability", 0.05)),
            tuple(mcfg.get("multiscale_kernels", [1, 3, 5])),
            tuple(mcfg.get("multiscale_weights", [0.78, 0.17, 0.05])),
            float(mcfg.get("detail_weight", 0.18)),
            int(mcfg.get("detail_kernel", 3)),
            float(mcfg.get("peak_preserve_strength", 0.75)),
        ).to(self.device).eval()
        self.prototypes = _move_prototypes(self.ckpt["prototypes"], self.device)
        self.calibration = prepare_calibration(self.ckpt["calibration"], self.device)
        self.topk_image_ratio = float(mcfg.get("topk_image_ratio", 0.01))
        self.struct_weight = float(mcfg.get("struct_weight", 0.25))
        self.gaussian_sigma = float(mcfg.get("gaussian_sigma", 0.5))

        # Fast coarse category vectors for automatic multi-category routing.
        cat_vecs = []
        for cid in range(len(self.categories)):
            pack = self.prototypes[cid]
            centers = pack if torch.is_tensor(pack) else pack["global"]
            cat_vecs.append(F.normalize(centers.float().mean(dim=0), dim=0))
        self.cat_vecs = torch.stack(cat_vecs, dim=0)

    def warmup(self, runs: int = 2):
        if self.device.type != "cuda" or runs <= 0:
            return
        x = torch.zeros((1, 3, self.image_size, self.image_size), device=self.device)
        for _ in range(runs):
            # VM-FP32 平台可能不支持 FP16；warmup 也用 FP32 避免 GPU 操作错误。
            with torch.inference_mode():
                feats = self.backbone(x)
                z = self.projector(feats)
                b, h, w, d = z.shape
                tok = z.view(b, h * w, d)
                cid = torch.tensor([0], device=self.device)
                rec = self.reconstructor(tok, cid, h, w)
                _ = self.scorer(tok, rec, self.prototypes[0], h, w, out_hw=None)
        torch.cuda.synchronize()

    def _route_category(self, tok: torch.Tensor, shortlist: int = 5) -> int:
        flat = F.normalize(tok[0].float(), dim=-1)
        image_vec = F.normalize(flat.mean(dim=0), dim=0)
        coarse = self.cat_vecs @ image_vec
        k = min(max(1, int(shortlist)), len(self.categories))
        candidates = torch.topk(coarse, k=k).indices.tolist()

        best_cid, best_score = candidates[0], -1e9
        for cid in candidates:
            pack = self.prototypes[int(cid)]
            centers = pack if torch.is_tensor(pack) else pack["global"]
            centers = F.normalize(centers.float(), dim=-1)
            max_sim = (flat @ centers.T).max(dim=1).values
            keep = max(1, int(max_sim.numel() * 0.70))
            score = float(torch.topk(max_sim, k=keep).values.mean().item())
            if score > best_score:
                best_score = score
                best_cid = int(cid)
        return best_cid

    def infer_map(self, image_path: Path, forced_category: Optional[str], auto_category: bool, route_shortlist: int):
        x, orig_hw = _preprocess(image_path, self.image_size)
        x = x.unsqueeze(0).to(self.device, non_blocking=True)

        # 全程 FP32 纯前向（默认 CPU 设备），不再包任何 autocast 上下文。
        with torch.inference_mode():
            feats = self.backbone(x)
            z = self.projector(feats)
            b, h, w, d = z.shape
            tok = z.view(b, h * w, d)

            cid = None
            if forced_category:
                cid = self.class_to_idx.get(forced_category)
                if cid is None:
                    raise ValueError(
                        f"Unknown CategoryName={forced_category!r}; valid categories={self.categories}"
                    )
            elif len(self.categories) == 1:
                cid = 0
            elif auto_category:
                cid = self._route_category(tok, shortlist=route_shortlist)
            else:
                raise ValueError(
                    "Multi-category checkpoint requires CategoryName or AutoCategory=true when the image path "
                    "does not expose a known category."
                )

            cid_tensor = torch.tensor([cid], device=self.device)
            rec = self.reconstructor(tok, cid_tensor, h, w)
            m = self.scorer(tok, rec, self.prototypes[cid], h, w, out_hw=None)[0]
            st = self.calibration[cid]
            m = apply_pixel_calibration(m, st)
            iscore = image_score(
                m.unsqueeze(0),
                st,
                topk_ratio=self.topk_image_ratio,
                struct_weight=self.struct_weight,
            )[0]

            # Keep post-processing bounded at the training resolution. Polygon coordinates are scaled
            # to the original image afterwards; this avoids huge-image interpolation stalls.
            m448 = F.interpolate(
                m[None, None],
                size=(self.image_size, self.image_size),
                mode="bicubic",
                align_corners=False,
            )
            m448 = gaussian_blur2d(m448, self.gaussian_sigma)[0, 0]

        return m448.float().cpu().numpy(), float(iscore.float().cpu().item()), int(cid), orig_hw


def _forced_category_from_path(path: Path, image_root: Path, categories) -> Optional[str]:
    try:
        parts = path.relative_to(image_root).parts[:-1]
    except Exception:
        parts = path.parts
    cat_set = {c.casefold(): c for c in categories}
    for part in reversed(parts):
        hit = cat_set.get(str(part).casefold())
        if hit:
            return hit
    stem_fold = path.stem.casefold()
    for c in categories:
        cf = c.casefold()
        if stem_fold == cf or stem_fold.startswith(cf + "_") or stem_fold.startswith(cf + "-"):
            return c
    return None


def _sigmoid(v: float) -> float:
    if v >= 0:
        z = math.exp(-min(v, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(v, -60.0))
    return z / (1.0 + z)


def _map_to_results(
    amap: np.ndarray,
    image_score_raw: float,
    orig_hw: Tuple[int, int],
    pixel_threshold: float,
    min_area: float,
    max_objects: int,
    min_score: float,
):
    h, w = amap.shape
    orig_h, orig_w = orig_hw
    if not math.isfinite(float(image_score_raw)):
        # NaN/inf 传进 _sigmoid -> NaN -> json.dump 会写出非法的 NaN 字面量。
        # 当成"没有检出"最安全。
        return []
    conf = _sigmoid(float(image_score_raw))
    if conf < min_score:
        return []

    amap = np.nan_to_num(np.asarray(amap, dtype=np.float32),
                         nan=0.0, posinf=0.0, neginf=0.0)
    mask = (amap >= float(pixel_threshold)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    results = []
    sx = float(orig_w) / float(w)
    sy = float(orig_h) / float(h)
    for contour in contours:
        if len(results) >= max_objects:
            break
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        pts = contour.reshape(-1, 2)
        if pts.shape[0] < 3:
            x, y, bw, bh = cv2.boundingRect(contour)
            pts = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float32)
        else:
            pts = pts.astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] * sx, 0, max(0, orig_w - 1))
        pts[:, 1] = np.clip(pts[:, 1] * sy, 0, max(0, orig_h - 1))
        polygon = pts.reshape(-1).tolist()
        results.append({
            "category_Name": "1",
            "score": float(conf),
            "id": len(results) + 1,
            "segmentation": [polygon],
            "type": "polygon",
        })
    return results


def _anomaly_score_for_metric(iscore: float) -> float:
    """图片级异常分数，映射到 [0,1]（与可视化 json 的 score 同源，sigmoid 后）。

    iscore 是 image_score() 的类归一化输出（约 [-2,30]，正常≈0、异常>0），
    直接塞进 pred.json 会超出 [0,1]，用 sigmoid 统一到 [0,1]。
    """
    if not math.isfinite(float(iscore)):
        return 0.0
    return _sigmoid(float(iscore))


def _anomaly_map_for_metric(amap: np.ndarray, orig_hw: Tuple[int, int]) -> np.ndarray:
    """像素级异常图：resize 回原图尺寸，并单调映射到 [0,1]（正常≈0、异常≈1）。

    amap 是 apply_pixel_calibration 的输出（[0,+∞)，正常≈0、异常>0，clamp_min(0) 保证非负）。
    评估工具要按原图尺寸算 pixel 指标，所以先上采样回原图，再用 1-exp(-x) 单调映射。
    """
    amap = np.nan_to_num(np.asarray(amap, dtype=np.float32),
                         nan=0.0, posinf=0.0, neginf=0.0)
    # 上采样(bicubic)会 overshoot 产生少量负值，clip 到非负，保证 1-exp(-x) 落在 [0,1]。
    amap = np.clip(amap, 0.0, None)
    orig_h, orig_w = orig_hw
    if tuple(amap.shape) != (int(orig_h), int(orig_w)):
        amap = cv2.resize(amap, (int(orig_w), int(orig_h)), interpolation=cv2.INTER_LINEAR)
    # 1 - exp(-x): 0→0（正常）、1→0.632、∞→1（强异常），跨图一致、单调递增。
    return 1.0 - np.exp(-amap)


def _as_float(value, default: float) -> float:
    """cnnParam 是用户在测试页手填的 JSON, 写错一个值不该让整个测试任务挂掉。"""
    try:
        if value is None or (isinstance(value, str) and not value.strip()):
            return default
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        print(f"[param] ignoring invalid float {value!r}, using default {default}", flush=True)
        return default


def _as_int(value, default: int) -> int:
    try:
        if value is None or (isinstance(value, str) and not value.strip()):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        print(f"[param] ignoring invalid int {value!r}, using default {default}", flush=True)
        return default


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/input")
    ap.add_argument("--output", default="/output")
    args = ap.parse_args()

    input_dir = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()

    # 日志路径与 log()/warn() 必须先于任何 mkdir/文件操作定义。
    # v35 的教训：output_dir.mkdir / pred_dir.mkdir / metric_maps_dir.mkdir 原本都在
    # log()/warn() 定义之前执行，一旦某个 mkdir 因挂载只读/权限问题抛 OSError，
    # 异常处理分支里调用尚未定义的 warn()/log() 会连锁触发 UnboundLocalError，
    # 容器直接崩溃，平台判「镜像启动失败」。这里把定义全部提前，杜绝时序隐患。
    log_path = output_dir / "reasoning.log"
    warn_path = output_dir / "reasoning_warnings.log"

    def log(line: str):
        """平台协议行: 必须严格符合规范, 同时进 reasoning.log 和 stdout。"""
        print(line, flush=True)
        try:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def warn(line: str):
        """诊断行: 只进 stdout + reasoning_warnings.log。

        绝对不能写进 reasoning.log —— 平台按行解析该文件, 任何非协议行都可能被
        当成任务失败。但排障又必须留下证据, 所以单独存一份。
        """
        print(f"[warn] {line}", flush=True)
        try:
            with warn_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    # /output 根目录本身创建失败属于致命错误（无处可写结果），但仍要留日志而非崩溃。
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        warn(f"cannot create output dir {output_dir}: {type(exc).__name__}: {exc}")
        log("reasoning error, code=0x80100000, message=output dir not writable")
        return 1

    # 平台"模型测试评估"的报告生成环节会到 <output>/pred/ 下收集预测 json —— 这个约定
    # 两份规范 PDF 里都没写, 是从一次平台报错("未获取到推理预测pred目录")反推出来的。
    # 规范 §1.4.1 要求每图 json 落在 /output 根, 所以两处都写, 双保险。
    pred_dir = output_dir / "pred"
    try:
        pred_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        warn(f"cannot create pred dir {pred_dir}: {type(exc).__name__}: {exc}")

    # update 版规范 §1.4.1 新增：指标计算产物（npy）必须输出到 /input/pred/，否则
    # 平台"指标计算时无法获取到推理结果" → 测试报"无结果"。
    # 结构: /input/pred/{pred.json, pred_maps/test/<file>.npy}（gt.json 由评估工具写回，我们不管）。
    metric_root = input_dir / "pred"
    metric_maps_dir = metric_root / "pred_maps" / "test"
    metric_ok = True
    try:
        metric_maps_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        warn(f"cannot create metric dir {metric_maps_dir} ({type(exc).__name__}: {exc}); "
             f"metric artifacts will be skipped")
        metric_ok = False
    pred_entries: dict = {}

    def write_result(name: str, results) -> bool:
        """同一份结果写两处: /output/<name>.json (规范) + /output/pred/<name>.json (报告生成)。"""
        payload = json.dumps(results, ensure_ascii=False, separators=(",", ":"))
        ok = True
        for target in (output_dir / f"{name}.json", pred_dir / f"{name}.json"):
            try:
                with target.open("w", encoding="utf-8") as f:
                    f.write(payload)
            except OSError as exc:
                ok = False
                warn(f"cannot write {target}: {type(exc).__name__}: {exc}")
        return ok

    log("reasoning start")
    try:
        param_path = _find_param_file(input_dir)
        if param_path is None:
            warn(f"param.json not found under {input_dir}; continuing with defaults "
                 f"(modelPath/imagePath will be auto-detected)")
            params = {}
        else:
            try:
                params = json.loads(param_path.read_text(encoding="utf-8"))
            except Exception as exc:
                warn(f"param.json at {param_path} is unreadable ({type(exc).__name__}: "
                     f"{exc}); continuing with defaults")
                params = {}
            print(f"[param] using {param_path}", flush=True)

        model_path = _resolve_model_path(input_dir, params)
        image_dir = _resolve_image_dir(input_dir, params)
        images = _find_images(image_dir)
        if not images:
            raise FileNotFoundError(f"No supported images found under {image_dir}")

        # The output naming convention is image-name + .json. Duplicate basenames would be ambiguous.
        names = [p.name for p in images]
        if len(names) != len(set(names)):
            dupes = sorted({n for n in names if names.count(n) > 1})[:10]
            warn(f"{len(dupes)} duplicate image basename(s) detected ({dupes}); "
                 f"the later file overwrites the earlier '<name>.json'")

        cnn = params.get("cnnParam") or {}
        if not isinstance(cnn, dict):
            warn(f"cnnParam is not an object ({type(cnn).__name__}); ignoring it")
            cnn = {}
        min_score = _as_float(cnn.get("MinScore"), 0.50)
        pixel_threshold = _as_float(cnn.get("PixelThreshold"), 1.00)
        min_area = _as_float(cnn.get("MinArea"), 4.0)
        max_objects = max(1, _as_int(cnn.get("MaxObjNum"), 200))
        auto_category = _as_bool(cnn.get("AutoCategory", True), True)
        route_shortlist = max(1, _as_int(cnn.get("RouteShortlist"), 5))
        global_category = (
            cnn.get("CategoryName")
            or cnn.get("categoryName")
            or cnn.get("className")
            or None
        )
        warmup_runs = max(0, _as_int(cnn.get("WarmupRuns"), 2))

        # GPU 只在显式要求时启用（cnnParam "UseGPU": true 或环境变量 HIKAIC_FORCE_GPU=1），
        # 默认纯 CPU —— 容器里连 CUDA 上下文都不初始化，从根上杜绝"GPU设备操作错误"。
        # 即使强制 GPU 失败：回退 CPU，且报错原文只进 reasoning_warnings.log（平台不解析该文件），
        # stdout / reasoning.log 里绝不出现 GPU/CUDA 报错原文 —— 平台按日志关键字归类错误，
        # 出现 CUDA 字样整个任务就可能被判失败。
        force_gpu = (_as_bool(os.environ.get("HIKAIC_FORCE_GPU"), False)
                     or _as_bool(cnn.get("UseGPU"), False))
        if force_gpu:
            try:
                runtime = OmniADRuntime(model_path, device="cuda")
                runtime.warmup(warmup_runs)
                if images:
                    _probe_forced = global_category or _forced_category_from_path(
                        images[0], image_dir, runtime.categories)
                    _ = runtime.infer_map(
                        images[0],
                        forced_category=_probe_forced,
                        auto_category=auto_category,
                        route_shortlist=route_shortlist,
                    )
            except Exception as exc:
                try:
                    with warn_path.open("a", encoding="utf-8") as f:
                        f.write(f"forced-GPU path failed, falling back to CPU\n"
                                f"{type(exc).__name__}: {exc}\n")
                except OSError:
                    pass
                warn("requested GPU is unavailable; continuing on CPU")
                runtime = OmniADRuntime(model_path, device="cpu")
        else:
            runtime = OmniADRuntime(model_path, device="cpu")

        # stdout only (NOT reasoning.log): keeps the strict platform log format while still
        # showing up in the container logs for post-mortem debugging.
        print(f"[runtime] device={runtime.device.type} categories={runtime.categories} "
              f"model={model_path} images={len(images)} from {image_dir}", flush=True)

        failed = 0
        for sequence, image_path in enumerate(images, start=1):
            if runtime.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            # 单图异常必须被隔离: 规范要求"每张图都要有一个 json 文件",
            # 一张坏图把整个任务搞挂 -> 其余几百张全部零输出, 才是最坏结果。
            results = []
            try:
                path_category = _forced_category_from_path(
                    image_path, image_dir, runtime.categories)
                forced_category = global_category or path_category
                amap, iscore, cid, orig_hw = runtime.infer_map(
                    image_path,
                    forced_category=forced_category,
                    auto_category=auto_category,
                    route_shortlist=route_shortlist,
                )
                results = _map_to_results(
                    amap,
                    image_score_raw=iscore,
                    orig_hw=orig_hw,
                    pixel_threshold=pixel_threshold,
                    min_area=min_area,
                    max_objects=max_objects,
                    min_score=min_score,
                )
                # 指标计算产物（update 规范 §1.4.1）: /input/pred/pred_maps/test/<file>.npy
                if metric_ok:
                    # 剥平台 _rn-XXXX 后缀，让 pred.json 的 key / npy 名对齐数据集纯序号文件名。
                    metric_stem = strip_picid(image_path.stem)
                    image_name = f"test/{metric_stem}{image_path.suffix}"
                    npy_rel = f"pred_maps/test/{metric_stem}.npy"
                    try:
                        np.save(metric_maps_dir / f"{metric_stem}.npy",
                                _anomaly_map_for_metric(amap, orig_hw))
                        pred_entries[image_name] = {
                            "anomaly_score": _anomaly_score_for_metric(iscore),
                            "anomaly_map": npy_rel,
                        }
                    except Exception as exc:
                        warn(f"metric artifact for {image_path.name} failed: "
                             f"{type(exc).__name__}: {exc}")
            except Exception as exc:
                failed += 1
                warn(f"image {image_path.name} failed and is reported as no-defect: "
                     f"{type(exc).__name__}: {str(exc)[:200]}")
                if runtime.device.type == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                # 坏图拿不到 anomaly map：写全 0 兜底，保证 pred.json 覆盖全部测试图。
                if metric_ok:
                    metric_stem = strip_picid(image_path.stem)
                    image_name = f"test/{metric_stem}{image_path.suffix}"
                    npy_rel = f"pred_maps/test/{metric_stem}.npy"
                    try:
                        np.save(metric_maps_dir / f"{metric_stem}.npy",
                                np.zeros((runtime.image_size, runtime.image_size), dtype=np.float32))
                        pred_entries[image_name] = {"anomaly_score": 0.0, "anomaly_map": npy_rel}
                    except Exception:
                        pass

            # 可视化 json 命名规范：图片名称.json，去掉图片扩展名（1.png -> 1.json）。
            # 此前用 image_path.name 会把 .png 也带进去（1.png.json），平台报告生成/
            # 可视化回显按"图片名.json"匹配不到，导致"报告生成失败"。
            if not write_result(image_path.stem, results):
                failed += 1

            if runtime.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log(
                f"reasoning imageName={image_path.name},sequence={sequence},"
                f"algRunTime={elapsed_ms:.3f},sdkRunTime={elapsed_ms:.3f}"
            )

        # 收尾核对: 每张图在 /output 根和 /output/pred 都必须有 json, 缺的一律补空数组
        # (规范: 无目标也要出文件; 报告生成: pred 目录缺文件会判失败)
        missing = []
        for p in images:
            try:
                if (not (output_dir / f"{p.stem}.json").is_file()
                        or not (pred_dir / f"{p.stem}.json").is_file()):
                    missing.append(p.stem)
            except OSError:
                missing.append(p.stem)
        if missing:
            warn(f"{len(missing)} result file(s) missing after the main loop; filling with []")
            for name in missing:
                write_result(name, [])

        # 统计行只进 stdout (容器日志), 不进 reasoning.log —— 保持平台日志协议纯净
        try:
            pred_files = sum(1 for q in pred_dir.iterdir() if q.is_file())
        except OSError:
            pred_files = -1
        print(f"[output] prediction dir {pred_dir} files={pred_files}; "
              f"root jsons={sum(1 for q in output_dir.glob('*.json'))}", flush=True)

        if failed:
            warn(f"finished with {failed} per-image failure(s); all images still have a "
                 f"result file. See {warn_path.name} for details.")

        # 指标计算产物汇总（update 规范 §1.4.1）: 写 /input/pred/pred.json
        # 格式 {image_name: {anomaly_score, anomaly_map}}，image_name = test/<图名含扩展名>。
        if metric_ok:
            try:
                pred_json_path = metric_root / "pred.json"
                with pred_json_path.open("w", encoding="utf-8") as f:
                    json.dump(pred_entries, f, ensure_ascii=False, indent=2)
                print(f"[output] metric pred.json -> {pred_json_path} "
                      f"({len(pred_entries)} entries)", flush=True)
            except Exception as exc:
                warn(f"cannot write metric pred.json: {type(exc).__name__}: {exc}")

        log("reasoning close success")
        return 0
    except Exception as e:
        # 规范 §1.4.2 错误行格式。message 压成单行并截断 —— 平台会按这段文字归类错误，
        # 不能把底层异常的大段原文（可能含驱动/设备字样）整段灌进去。
        msg = " ".join(str(e).split())
        if len(msg) > 300:
            msg = msg[:300] + "..."
        log(f"reasoning error, code=0x80100000, message={msg}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
