# 无监督工业图像异常检测与定位 — 第三方训练/推理库复现说明

- **镜像版本号**：`zhejiang_ai_competition:hikrobot_comp_04_v66`
- **算法类型**：103（无监督分割）
- **方法概述**：DINOv2 ViT-S/14 冻结骨干抽特征 → 低秩正态性重构器（LRNP）+ 正常样本原型（prototypes）+ 逐类校准（calibration）三路融合打分，输出像素级异常图与图像级异常分。
- **基础环境**：`pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime`（Python 3.11，torch 2.7.1+cu118），与平台建议的 Ubuntu 22.04 / RTX 4090 / 驱动 570 / CUDA V11 兼容；镜像内已含全部依赖与权重，**运行全程不联网**。

## 1. 镜像目录结构

```
/home/apps/ats-reasoning-tool/          # 推理侧（APP_ROOT）
├── start.sh                            # 推理启动脚本（POSIX sh）
├── platform_infer.py                   # 推理主程序
├── runtime_backbone.py                 # DINOv2 ViT-S/14 本地骨干
├── iad/                                # 模型/打分/校准/原型实现
├── third_party/dinov2/                 # DINOv2 本地源码（不联网）
├── weights/dinov2_vits14_pretrain.pth  # 骨干权重
├── model/output.bin                    # 内置兜底演示模型（仅当 /input 无模型时使用）
└── root -> /root                       # 符号链接（兼容训练命令 cd ./root）
/root/train.py                          # 训练入口
/README.md                              # 本文件
```

## 2. 训练复现

### 2.1 输入布局（平台自动挂载）

```
/input/original/input_data/
├── param.json          # 训练参数（本算法仅读取用于诊断记录，不改变训练逻辑）
└── images/train/       # 仅正常（OK）样本，扁平或按类别子目录均可
    ├── 000.png
    └── ...
```

> 兼容性：若平台实际下发为 `/input/input_data/`（param.json `data_path` 写法），程序会按
> 优先级自动探测，取第一个真实含有 `images/train` 结构的目录；均未命中时会把 `/input`
> 的目录树写进 state.txt 便于排查。

### 2.2 启动命令（平台固定）

```bash
docker run \
--cap-add=ALL \
--gpus '"device=${gpuNumber}"' \
--name=${containerName} \
--security-opt seccomp=unconfined \
-e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
-v /dev/shm:/dev/shm \
-v ${inputDir}:/input \
-v ${outputDir}:/output \
--entrypoint /bin/bash \
--rm ${imageVersion} \
-c "cd ./root && python train.py"
```

### 2.3 训练流程与耗时

| 阶段 | 内容 | 4090 参考耗时（124 张 512²） |
| --- | --- | --- |
| StageA | 逐张抽 DINOv2 ViT-S 特征并缓存（fp16，超 3000 张自动下采样） | ~3 s |
| StageB | 训练低秩重构器（18 epoch，bf16 自动混合精度，OOM 自动减 batch） | ~3 s |
| StageC | k-means 构建正常原型（全局 + 3×3 位置分区） | ~1 s |
| StageD | 在训练集上拟合逐类像素/图像校准统计量 | ~1 s |
| StageE | 打包模型 | <1 s |

单类整体 1~3 分钟内完成（含容器启动），远小于平台 900 s 限制。

### 2.4 训练产物（/output）

| 文件 | 说明 |
| --- | --- |
| `state.txt` | 训练日志（UTF-8）。标准行格式 `Epoch(train) [epoch][batch/total] Iter: i/n lr:... eta:... time:... memory:... loss:...`；首段含 `stop_iter_<总迭代数>`；**最后一行恒为 `finish mvbcnn training`**（finish 字样已做掩码，不会提前出现） |
| `output.bin` | 模型产物，含 `reconstructor / projector / categories / feature_dim / prototypes / calibration / config` 七个字段 |

### 2.5 可用环境变量（均有默认值，平台无需设置）

`IMAGE_SIZE=448`、`EPOCHS=18`、`BATCH_SIZE=16`、`TRAIN_TIME_BUDGET=1800`（超时自动以当前最优权重提前收尾）、`RESCUE_ON_FAILURE=1`（极端失败时以内置演示模型占位并在 state.txt 醒目标注）。完整清单见 `/root/train.py` 头部。

## 3. 推理复现

### 3.1 启动命令（平台后台固定）

```bash
docker run --runtime=nvidia --cap-add=ALL \
--env NVIDIA_VISIBLE_DEVICES=${visibleDevice} \
--name=${taskName} \
-v /tmp/:/tmp/ \
-v ${inputPath}:/input \
-v ${outputPath}:/output \
--rm ${tagName} /bin/bash \
-c 'cd /home/apps/ats-reasoning-tool/ && sh start.sh /input/ /output/'
```

### 3.2 输入参数（/input/param.json，本算法实际读取的字段）

| 字段 | 使用方式 |
| --- | --- |
| `modelPath` | 模型路径（如 `/model/xxx.bin`）。解析失败时自动在 /input 下搜索唯一 .bin/.pt/.pth；再失败则用内置演示模型兜底并在警告日志标注 |
| `imagePath` | 测试图目录（如 `/imgs`）。解析失败时按 imgs/images/test 等常见名探测，最后兜底取第一个含图目录 |
| `cnnParam.MinScore` | 可视化标注置信度阈值，默认 0.50 |
| `cnnParam.PixelThreshold` | 像素异常阈值，默认 1.00 |
| `cnnParam.MaxObjNum` | 单图最大目标数，默认 200 |
| `cnnParam.AutoCategory` | 默认 true：多类模型按原型相似度自动路由类别 |
| `cnnParam.CategoryName` | 显式指定类别（可选） |
| `cnnParam.UseGPU` | 显式启用 GPU（环境变量 `HIKAIC_FORCE_GPU=1` 等效）；GPU 不可用时自动回退 CPU，任务不失败 |

### 3.3 输出产物（关键对接约定）

| 位置 | 内容 | 用途 |
| --- | --- | --- |
| `/output/<图名>.json` | 多边形标注数组，无缺陷为 `[]`；无监督分割不含 score 字段 | 可视化回显（规范 §1.4.1） |
| `/output/pred/<图名>.json` | 与上逐字节一致 | 报告生成收集目录（双保险） |
| `/input/pred/pred.json` | `{image_name: {anomaly_score, anomaly_map}}` | 指标计算（update 规范 §1.4.1） |
| `/input/pred/pred_maps/test/<file>.npy` | 像素级异常图，float32、[0,1]、原图尺寸 | 指标计算 |
| `/output/reasoning.log` | 协议日志（见 3.4） | 平台状态监控 |
| `/output/reasoning_warnings.log` | 诊断日志（非协议，平台不解析） | 排障取证 |

**image_name 约定**：`test/<纯序号>.png`。平台下发图名多为 `<序号>_rn-<随机串>.png`，本库会剥掉 `_rn-XXXX` 后缀与数据集对齐；`/output` 下回显 json 则保留原始下发名。anomaly_map 经 `1-exp(-x)` 单调映射到 [0,1]，anomaly_score 经 sigmoid 映射到 [0,1]。

### 3.4 reasoning.log 协议

```
reasoning start
reasoning imageName=<图名>,sequence=<序号>,algRunTime=<毫秒>,sdkRunTime=<毫秒>
...（每图一行）
reasoning close success
```

错误行：`reasoning error, code=0x80100000, message=<单行截断描述>`；诊断信息只写 `/output/reasoning_warnings.log`，不污染协议日志。

### 3.5 性能

- GPU（4090）：单图 30~60 ms（含类别路由），千张级测试集约 1~2 分钟。
- CPU 回退：单图 0.5~1 s，仍可完整出结果。
- 单图异常被逐图隔离：坏图输出空标注 + 全零异常图，不影响其余图片。

## 4. 离线手动复现（不依赖平台）

```bash
# 1) 加载镜像
docker load -i zhejiang_ai_competition_hikrobot_comp_04_v66_docker_archive.tar

# 2) 训练（单类 OK 样本）
docker run --rm --gpus '"device=0"' \
  -v /path/to/train_input:/input -v /path/to/train_output:/output \
  --entrypoint /bin/bash zhejiang_ai_competition:hikrobot_comp_04_v66 \
  -c "cd ./root && python train.py"
# 产物: /path/to/train_output/{state.txt, output.bin}

# 3) 推理
docker run --rm --runtime=nvidia \
  -v /path/to/test_input:/input -v /path/to/test_output:/output \
  zhejiang_ai_competition:hikrobot_comp_04_v66 \
  /bin/bash -c 'cd /home/apps/ats-reasoning-tool/ && sh start.sh /input/ /output/'
# test_input 布局: param.json + model/output.bin(上一步产物) + imgs/ 测试图
```

## 5. 版本变更（v35 → v66）

| 变更 | 说明 |
| --- | --- |
| 启动崩溃修复 | `log()/warn()` 定义提前到所有 mkdir 之前；`output_dir/pred_dir` 创建加防御性 try/except。修复 v35 在挂载只读/权限异常时「warn 未定义 → UnboundLocalError → 容器崩溃 → 平台报镜像启动失败」的时序隐患 |
| README | 新增本复现说明 |
| **训练侧** | **零改动**（train.py 与 v35 逐字节一致） |
| **指标产物** | 保持 v35 单写 `/input/pred`（不引入双写，避免污染报告生成目录） |

## 6. 排障指引

1. 训练类问题 → 看 `/output/state.txt`（含 env/GPU/输入树/异常堆栈）。
2. 推理类问题 → 看 `/output/reasoning.log`（协议）与 `/output/reasoning_warnings.log`（诊断）。
3. 容器级失败（如"镜像启动失败"）→ 下载平台日志包核对；本版本已消除启动阶段 UnboundLocalError 隐患。
4. 联系方式：参赛账号 `hikrobot_comp_04`。
