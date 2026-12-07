# v66 模块消融实验包

对提交镜像 `zhejiang_ai_competition:hikrobot_comp_04_v66` 的算法做**严格控制变量**的模块消融。
8 个配置、30 个类别、5 项指标,结果直接打到终端。

## 1. 一键运行(推荐)

```bash
cd ablation
bash run_parallel.sh 8          # 用 8 张卡并行,30 类按轮转切分
```

跑完自动调用 `merge_ablation.py`,在终端打印两张最终表,并落盘:

| 产物 | 内容 |
| --- | --- |
| `logs/run_parallel.log` | 调度日志 |
| `logs/part<i>.log` | 每个分片的完整输出(逐类逐配置) |
| `results/ablation_results_merged.json` | 宏平均 + 池化 + **逐类逐配置明细** |
| `results/ablation_macro_merged.csv` | 8 行汇总表(可直接贴文档) |
| `cache/<cat>.pt` | 特征缓存(约 3.5 GB) |
| `cache/<cat>_proto.pt`、`cache/<cat>_lrnp_{A,B}.pt` | 原型 / LRNP 权重缓存 |

单卡串行(调试或只跑几类):

```bash
PY=/path/to/conda/envs/omin/bin/python  # any env with torch>=2.0
CUDA_VISIBLE_DEVICES=0 $PY run_ablation.py --classes cloth3 led --device cuda
```

常用参数:`--classes`(指定类别)、`--only`(指定配置)、`--epochs`、`--max-train/--max-test`(快速试跑)、
`--no-cache`(重抽特征)、`--list-classes`(只列可评测类别)、`--tag`(分片结果文件名后缀)。

## 2. 八个配置各自消融了什么

| 配置 | 开关(唯一改动) | 生效位置 |
| --- | --- | --- |
| Full Model | 无 | v66 默认超参 |
| w/o LRNP | `recon_weight=0, proto_weight=1, detail_weight=0` | 重构项与依赖 rec 的 DCR 一并关闭,且不训练 LRNP |
| w/o PAPR | `position_weight=0` | `AnomalyScorer.prototype_distance` 只用全局原型 |
| w/o DCR | `detail_weight=0` | 跳过高频细节残差分支 |
| w/o PPMF | `multiscale_kernels=(1,), peak_preserve_strength=0` | `_multiscale_fuse` 原样返回 |
| w/o SRPC | `spatial_weight=0` | 校准只保留全局分位数,不做逐像素定标 |
| w/o RCIC | `rcic=False` | 图像分不做类归一化(去掉 `image_center/image_scale`) |
| w/o Pseudo-Anomaly | `perturb_prob=0` | `rectangular_perturb` 不注入伪异常,LRNP 只在干净特征上自重构 |

## 3. 控制变量的三条实现约定

1. **特征只抽一次**:DINOv2 前向与消融开关无关,30 类的 train/test 特征抽完缓存到磁盘,8 个配置共用;
2. **LRNP 构造前 reseed**:`seed_everything(3407)` 后再建模型,使变体 A(有伪异常)与变体 B(无伪异常)
   的**初始权重逐元素相同**,差异只来自扰动开关;
3. **校准按各自配置重拟合**:每个配置都是一个完整系统(自己的 scorer 跑 train 图 → 自己的分位数统计),
   而不是在 Full 的校准上再改开关。原型与 LRNP 权重按"配置指纹"共享,相同指纹只算一次。

## 4. 评测口径(与你们已有 30 类表一致)

逐字复用 `_ssh/v14_full30.py` 的实现:

- **P-AP / P-F1**:同一类所有测试图的像素**池化**后 `average_precision_score`;F1 取 PR 曲线最大值(阈值最优);
- **I-AP / I-F1**:类内图像级 AP 与 PR 曲线最大 F1;
- **P-AUPRO**:每张有缺陷的图取 20 个均匀阈值,合并所有 `(fpr, pro)` 点排序后 `trapz`。

与官方 MVTec 协议的差异(没做负像素采样、没做 region 连通域切分与 `fpr<0.3` 截断归一)是**刻意保留**的,
目的是与你们既有表格同尺子比较;若要出官方口径需另跑官方 evaluator。

评测预处理同样对齐 `v14_full30.py`:`Image.BILINEAR` resize 到 448、ImageNet 均值方差、
异常图 `BILINEAR` 上采样回原图尺寸、GT `NEAREST`。

## 5. 关于 w/o RCIC 必须知道的口径问题

RCIC 是**类内仿射变换**。对"按类计算"的 I-AP / I-F1 而言,类内单调变换不改变排序 ⇒
**按类口径下 w/o RCIC 的 Δ 恒为 0,这不是 bug**。

因此本包额外输出一张 **跨类池化图像级指标表**(把 30 类全部测试图混在一起算 I-AP / I-F1),
这才是 RCIC 真正的的作用面 —— 它存在的意义就是让 30 个类别的分数可比。
看 RCIC 的贡献,只看这张池化表。

## 6. 依赖与自包含性

- 代码:`iad/`(v66 原样,未改一行)、`runtime_backbone.py`(v66 原样)、`abl/`(消融编排)、
  `run_ablation.py`、`merge_ablation.py`、`run_parallel.sh`、`smoke_synth.py`
- `third_party/dinov2/`:DINOv2 源码(离线)
- `weights/dinov2_vits14_pretrain.pth`:骨干权重,SHA-256 `b938bf1bc15cd2ec…`(与镜像内逐字节相同)
- 运行环境:Python 3.10 / torch 2.0.1+cu117(服务器上的一个 conda 环境,等价环境均可 /
  numpy / Pillow / scikit-learn)。sklearn 缺失时 `abl/metrics.py` 内置纯 numpy 等价实现兜底。
- **不依赖** torchvision、opencv、平台 offline_eval。

## 7. 本地无数据自检

```bash
$PY smoke_synth.py                      # 生成 2 类合成数据
$PY run_ablation.py --dataset ./_smoke_dataset --device cpu --epochs 2
```
用于在换机器/改代码后确认整条链路(抽特征→训练→原型→校准→评测→汇总)仍然通。
