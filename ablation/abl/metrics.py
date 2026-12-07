# -*- coding: utf-8 -*-
"""评测口径:逐字复用 _ssh/v14_full30.py 的实现,保证消融数字与你已有的 30 类表同口径。

口径要点(务必知悉,与官方 MVTec 略有差异):
  * P-AP / P-F1: 同一类所有测试图的像素**池化**后算 average_precision_score / PR 曲线最大 F1,
    无负像素采样、无 region-based 30% leak;good 图贡献全 0 掩码。
  * I-AP / I-F1: 类内图像级 average_precision_score / PR 曲线最大 F1(阈值最优)。
  * P-AUPRO: 对每张有缺陷的图取 20 个均匀阈值,把所有 (fpr, pro) 点合并排序后 trapz。
    这不是官方 per-region PRO(没做区域连通域切分、没做 fpr<0.3 截断与归一化),
    但与你现有表格一致 —— 消融要的是同一把尺子。
"""
from typing import List, Optional

import numpy as np

try:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    def _ap(y_true, y_score):
        return float(average_precision_score(y_true, y_score))

    def _max_f1(y_true, y_score):
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        return float((2 * prec * rec / (prec + rec + 1e-8)).max())
except Exception:                                    # sklearn 缺失时的纯 numpy 等价实现
    def _ap(y_true, y_score):
        y_true = np.asarray(y_true).astype(np.int64)
        y_score = np.asarray(y_score, dtype=np.float64)
        pos = int(y_true.sum())
        if pos == 0 or pos == len(y_true):
            return 0.0
        order = np.argsort(-y_score, kind="mergesort")
        t = y_true[order]
        tp = np.cumsum(t)
        fp = np.cumsum(1 - t)
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / pos
        return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))

    def _max_f1(y_true, y_score):
        y_true = np.asarray(y_true).astype(np.int64)
        y_score = np.asarray(y_score, dtype=np.float64)
        pos = int(y_true.sum())
        if pos == 0:
            return 0.0
        order = np.argsort(-y_score, kind="mergesort")
        t = y_true[order]
        tp = np.cumsum(t)
        fp = np.cumsum(1 - t)
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / pos
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-8)
        return float(f1.max())


def compute_pro(gt_masks: List[np.ndarray], pred_scores: List[np.ndarray], n_thresh: int = 20) -> float:
    """v14_full30.py:24-42 原样搬运。"""
    fpr_list, pro_list = [], []
    for gi, g in enumerate(gt_masks):
        s = pred_scores[gi]
        if g.sum() == 0:
            continue
        for t in np.linspace(np.min(s), np.max(s), n_thresh):
            binary = (s >= t).astype(np.uint8)
            tp = (binary & g).sum()
            fp = (binary & (1 - g)).sum()
            fpr = fp / max((1 - g).sum(), 1)
            pro = tp / max(g.sum(), 1)
            fpr_list.append(fpr)
            pro_list.append(pro)
    if not pro_list:
        return 0.0
    idx = np.argsort(fpr_list)
    fpr_list = np.array(fpr_list)[idx]
    pro_list = np.array(pro_list)[idx]
    return float(np.trapz(pro_list, fpr_list))


def metrics_from_maps(px_maps: List[np.ndarray], px_gts: List[Optional[np.ndarray]],
                     img_scores: List[float], img_labels: List[int]) -> dict:
    """输入单类的逐图异常图 / GT / 图像分,返回五个指标。"""
    scores = np.asarray(img_scores, dtype=np.float64)
    labels = np.asarray(img_labels, dtype=np.int64)
    if labels.sum() > 0 and (labels == 0).sum() > 0:
        i_ap = _ap(labels, scores)
        i_f1 = _max_f1(labels, scores)
    else:
        i_ap = i_f1 = 0.0

    flat_pred = np.concatenate([m.ravel() for m in px_maps])
    flat_gt = np.concatenate([
        (g.ravel() if g is not None else np.zeros(m.size, dtype=np.uint8))
        for g, m in zip(px_gts, px_maps)]).astype(np.uint8)
    flat_gt = (flat_gt > 0).astype(np.uint8)
    if flat_gt.sum() > 0 and (flat_gt == 0).sum() > 0:
        p_ap = _ap(flat_gt, flat_pred)
        p_f1 = _max_f1(flat_gt, flat_pred)
    else:
        p_ap = p_f1 = 0.0

    valid = [(g, m) for g, m in zip(px_gts, px_maps) if g is not None and g.sum() > 0]
    p_aupro = compute_pro([g for g, _ in valid], [m for _, m in valid]) if valid else 0.0
    return dict(p_ap=p_ap, p_f1=p_f1, p_aupro=p_aupro, i_ap=i_ap, i_f1=i_f1,
                n_defect_imgs=len(valid), n_test_imgs=len(px_maps))
