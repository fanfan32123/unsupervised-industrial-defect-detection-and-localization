# -*- coding: utf-8 -*-
"""消融实验配置的唯一来源。

设计原则(严格控制变量):
  * 8 个配置共用同一批特征缓存、同一 seed、同一训练图列表、同一评测口径;
  * 每个配置只改它要消融的那一个开关,其余超参一律等于 v66 默认值;
  * 配置间的派生关系(lrnp_variant / uses_recon)由本模块计算,不在别处硬编码。

开关与 v66 源码的对应关系:
  w/o LRNP        -> recon_weight=0 + detail_weight=0(DCR 依赖 rec,必须一并关闭)
  w/o PAPR        -> position_weight=0 -> AnomalyScorer.prototype_distance 只返回 global_dist
  w/o DCR         -> detail_weight=0
  w/o PPMF        -> multiscale_kernels=(1,) -> _multiscale_fuse 原样返回 + peak_preserve=0
  w/o SRPC        -> fit_class_calibration(spatial_weight=0) -> spatial_alpha=0
  w/o RCIC        -> 从 calibration stats 里剔除 image_center/image_scale -> image_score 返回 raw
  w/o Pseudo-Ano  -> rectangular_perturb(prob=0) 原样返回 tokens
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple

# v66 默认超参(取自 app/train.py 的环境变量默认值,逐项一致)
DEFAULTS: Dict = {
    # 骨干 / 特征
    "image_size": 448, "last_n_layers": 4, "feature_dim": 384,
    # LRNP 结构
    "num_latents": 64, "latent_layers": 2, "num_heads": 8,
    "mlp_ratio": 4.0, "dropout": 0.1,
    # LRNP 训练
    "epochs": 18, "batch_size": 16, "lr": 2e-4, "weight_decay": 1e-4,
    "grad_clip": 5.0, "seed": 3407,
    # 自监督伪异常
    "perturb_prob": 0.55, "perturb_ratio": 0.2, "hard_ratio": 0.7,
    # 打分融合
    "recon_weight": 0.7, "proto_weight": 0.3,
    "local_contrast_weight": 0.1, "gaussian_sigma": 0.8,
    "position_weight": 0.25, "position_min_reliability": 0.05,
    "multiscale_kernels": (1, 3, 7), "multiscale_weights": (0.65, 0.25, 0.1),
    "detail_weight": 0.18, "detail_kernel": 3, "peak_preserve_strength": 0.75,
    # 原型
    "proto_k": 48, "proto_sample_per_class": 30000, "proto_tokens_per_image": 768,
    "proto_iters": 12, "position_grid": 3, "position_proto_k": 12,
    # 校准
    "topk_image_ratio": 0.01, "struct_weight": 0.25,
    "spatial_weight": 0.60, "spatial_min_samples": 8,
    # 图像级归一化(RCIC)开关
    "rcic": True,
}


@dataclass
class AblConfig:
    name: str                      # 终端/表格里显示的配置名
    question: str                  # 该配置主要验证什么
    priority: str                  # 你给的优先级
    overrides: Dict = field(default_factory=dict)

    def merged(self) -> Dict:
        cfg = dict(DEFAULTS)
        cfg.update(self.overrides)
        return cfg

    @property
    def uses_recon(self) -> bool:
        """该配置在打分时是否需要重构分支的输出(rec 被 recon 项或 DCR 项用到)。"""
        c = self.merged()
        return c["recon_weight"] > 0 or c["detail_weight"] > 0

    @property
    def lrnp_variant(self) -> str:
        """LRNP 权重指纹: 相同指纹只训练一次,8 个配置共享。"""
        if not self.uses_recon:
            return "none"
        c = self.merged()
        return "A" if c["perturb_prob"] > 0 else "B"

    def fingerprint(self) -> Tuple:
        """影响「训练产物」的全部因素;指纹相同的配置复用同一套权重/原型/校准。"""
        c = self.merged()
        return (self.lrnp_variant,
                c["spatial_weight"], c["topk_image_ratio"], c["struct_weight"],
                c["recon_weight"], c["proto_weight"], c["detail_weight"], c["detail_kernel"],
                c["position_weight"], c["position_min_reliability"],
                tuple(c["multiscale_kernels"]), tuple(c["multiscale_weights"]),
                c["peak_preserve_strength"], c["local_contrast_weight"], c["gaussian_sigma"],
                c["proto_k"], c["position_grid"], c["position_proto_k"], c["rcic"])


# 8 个消融配置(顺序 = 你表格顺序)
CONFIGS = [
    AblConfig("Full Model", "完整算法基准性能", "必须", {}),
    AblConfig("w/o LRNP", "低秩重构分支是否有效", "最高",
              {"recon_weight": 0.0, "proto_weight": 1.0, "detail_weight": 0.0}),
    AblConfig("w/o PAPR", "位置感知原型是否有效", "高", {"position_weight": 0.0}),
    AblConfig("w/o DCR", "高频细节增强是否有效", "高", {"detail_weight": 0.0}),
    AblConfig("w/o PPMF", "多尺度保峰是否有效", "高",
              {"multiscale_kernels": (1,), "multiscale_weights": (1.0,),
               "peak_preserve_strength": 0.0}),
    AblConfig("w/o SRPC", "空间统计校准是否有效", "高", {"spatial_weight": 0.0}),
    AblConfig("w/o RCIC", "图像级校准是否有效", "高", {"rcic": False}),
    AblConfig("w/o Pseudo-Anomaly", "自监督特征扰动是否有效", "高", {"perturb_prob": 0.0}),
]

METRIC_ORDER = ["p_ap", "p_f1", "p_aupro", "i_ap", "i_f1"]
METRIC_LABEL = {"p_ap": "P-AP", "p_f1": "P-F1", "p_aupro": "P-AUPRO",
                "i_ap": "I-AP", "i_f1": "I-F1"}
