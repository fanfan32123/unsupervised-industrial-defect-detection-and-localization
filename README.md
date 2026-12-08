<div align="center">

# UniDINO-AD

**Unsupervised Industrial Defect Detection and Pixel-Level Localization across 30 Categories**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1%20CUDA%2011.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-Frozen%20DINOv2%20ViT--S%2F14-7B61FF?style=flat-square)](https://github.com/facebookresearch/dinov2)
[![Docker](https://img.shields.io/badge/Deployment-Fully%20Offline%20Docker-2496ED?style=flat-square&logo=docker&logoColor=white)](#3-reproduce)
[![Competition](https://img.shields.io/badge/Zhejiang%20AI%20Competition%202026-Type%20103-2EA44F?style=flat-square)](#5-results)

[Architecture](#architecture) · [Method](#1-method) · [Layout](#2-repository-layout) · [Reproduce](#3-reproduce) · [Evaluation](#4-evaluation-protocol) · [Results](#5-results) · [Engineering Notes](#6-engineering-notes-worth-stealing) · [中文摘要](#7-中文摘要)

</div>

---

## Overview

**UniDINO-AD** is a **normal-only (unsupervised)** industrial defect detection and pixel-level localization framework spanning **30 industrial product categories**, packaged as a fully offline Docker image for the HikRobot AI training platform (Zhejiang AI Competition 2026, algorithm type `103` — unsupervised segmentation).

During training, the system sees **only OK (defect-free) images** — zero defect samples, zero pixel annotations, and zero backbone fine-tuning. Training completes in **1–3 minutes per category** on a single RTX 4090, and inference runs completely offline with strict platform-protocol hardening.

| Metric (30-Category Macro Mean) | P-AP ↑ | P-F1 ↑ | P-AUPRO ↑ | I-AP ↑ | I-F1 ↑ | Latency ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 0.4473 | 0.5646 | 0.8682 | 0.8601 | 0.8286 | 98.2 ms |
| **UniDINO-AD (Full)** | **0.5602** | **0.6759** | **0.9422** | **0.9299** | **0.9063** | 108.2 ms |
| **Gain ($`\Delta = \text{Full} - \text{Baseline}`$)** | **+0.1129** | **+0.1113** | **+0.0740** | **+0.0698** | **+0.0777** | +10.0 ms |

---

## Architecture

```mermaid
flowchart TB
    Input["OK Training / Test Image (448x448 RGB)"] --> Backbone["Frozen DINOv2 ViT-S/14 (Last 4 Blocks, Layer-Weighted L2 Fusion)"]
    Backbone --> Tokens["32x32x384 Spatial Patch Tokens"]

    Tokens --> LRNP["1. LRNP Low-Rank Normality Reconstructor (Perceiver + Pseudo-Anomaly)"]
    Tokens --> PAPR["2. PAPR Position-Aware Prototypes (Global k=48 + 3x3 Regional k=12)"]
    Tokens --> DCR["3. DCR High-Frequency Detail Residual (3x3 Local High-Pass RMS)"]
    LRNP --> DCR

    LRNP --> Fuse["4. PPMF Peak-Preserving Multi-Scale Fusion (Boundary-Safe Pooling)"]
    PAPR --> Fuse
    DCR --> Fuse

    Fuse --> SRPC["5a. SRPC Spatial Robust Pixel Calibration (Normal-Only Shrinkage)"]
    SRPC --> PixelMap["Pixel Anomaly Map (1 - exp(-s) in [0, 1])"]
    SRPC --> RCIC["5b. RCIC Robust Class-Normalized Image Score (Top-1% + 7-D Descriptor)"]
```

---

## 1. Method

Five cooperating modules built on a frozen self-supervised vision backbone. Every component is independently ablated in [§5 Results](#5-results).

### 1.1 Frozen Feature Extractor

| Component | Specification |
| :--- | :--- |
| **Backbone** | DINOv2 **ViT-S/14**, all parameters frozen (`requires_grad_(False)`, `eval()`) |
| **Preprocessing** | RGB $`\to`$ `PIL.Image.resize((448, 448), BICUBIC)` $`\to`$ $[0, 1]$ $`\to`$ ImageNet mean/std |
| **Token Extraction** | `get_intermediate_layers(n=4, reshape=True, norm=True)` $`\to`$ last 4 blocks, each $`32 \times 32 \times 384`$ |
| **Projector** | `FixedFeatureProjector`: deterministic QR-orthogonalized projection ($`384 \to 384`$, identity here), never trained |
| **Precision & Cache** | FP16 `autocast`, forward-only; patch features cached on host as FP16 (`app/runtime_backbone.py`) |

The last four transformer blocks $`T_1, \dots, T_4`$ are L2-normalized individually and combined via normalized layer weights:

```math
F = \sum_{\ell=1}^{4} w_\ell\,\frac{T_\ell}{\lVert T_\ell \rVert_2}, \qquad w = \frac{[1,\, 2,\, 3,\, 4]}{10}, \qquad F \in \mathbb{R}^{32 \times 32 \times 384}.
```

Patch tokens (rather than the global `[CLS]` token) serve as the native scoring unit, preserving fine spatial localization directly.

---

### 1.2 LRNP — Low-Rank Normality Reconstructor

A Perceiver-style latent bottleneck (`iad/model.py:LowRankNormalityReconstructor`) learns the **normal appearance manifold** across categories and reconstructs what each patch *should* look like on a defect-free part:

- **Architecture**: $64$ learnable latents $`\times 384`$, $2$ latent self-attention + FFN blocks, $8$ heads, MLP ratio $4$, dropout $0.1$.
- **Class & Spatial Conditioning**: a learned class embedding is added to both the latents and fixed 2-D sin/cos positional output queries, allowing one unified network to reconstruct onto the exact $`32 \times 32`$ token grid for all categories.
- **Optimization**: AdamW ($`\mathrm{lr} = 2\times 10^{-4}`$, $`\mathrm{wd} = 10^{-4}`$), 18 epochs, batch size 16, `CosineAnnealingWarmRestarts(T_0=6)`, gradient-norm clip $5.0$, BF16 AMP (falling back to FP32, never bare FP16), `seed = 3407`.
- **Robustness**: automatic OOM batch-size probing ($`16 \to 1`$) and a `TRAIN_TIME_BUDGET=1800 s` guard saving the best epoch weights cleanly.

**Composite Hard-Token Reconstruction Loss.** For target tokens $`t_i`$ and unit-normalized reconstructions $`\widehat{t}_i`$, LRNP minimizes the mean over the **top-70% hardest tokens** $`\Omega_{0.7}`$ per image (online hard-token mining):

```math
\mathcal{L}_{\mathrm{LRNP}} = \frac{1}{\lvert \Omega_{0.7} \rvert}\sum_{i \in \Omega_{0.7}} \Bigl(\bigl(1 - \cos(t_i, \widehat{t}_i)\bigr) + 0.5\,\mathrm{SmoothL1}(t_i, \widehat{t}_i)\Bigr).
```

---

### 1.3 Pseudo-Anomaly — Self-Supervised Rectangular Perturbation

Reconstructing clean inputs directly allows LRNP to collapse toward an identity map with weak defect contrast. With probability $p = 0.55$, a rectangular patch covering 20% of the $`32 \times 32`$ token grid is replaced by tokens from **another image in the same batch** plus Gaussian noise (`iad/model.py:rectangular_perturb`, `train.py:753`), while keeping the clean original tokens as the reconstruction target:

```math
\tilde{x}_{\mathrm{patch}} = \frac{x_{\mathrm{src}} + \epsilon}{\lVert x_{\mathrm{src}} + \epsilon \rVert_2}, \qquad \epsilon \sim \mathcal{N}\bigl(0,\, 0.05^2 I\bigr).
```

This forces LRNP to *project anomalous appearances back onto the normal manifold*, producing sharp reconstruction residuals on real defects.

---

### 1.4 PAPR — Position-Aware Prototypes

`build_prototypes()` (`iad/prototypes.py`) runs spherical $k$-means over normal patch tokens per category:

- **Global prototypes**: $k = 48$ centers (up to 30,000 sampled tokens/class, 768 tokens/image, 12 Lloyd iterations).
- **Positional prototypes**: the $`32 \times 32`$ grid is partitioned into a $`3 \times 3`$ spatial layout with $k = 12$ centers per cell.

Because rigid industrial parts (bottle bottoms, connectors) are position-dependent whereas textures (cloth, webbing) are translation-invariant, each category receives an automatic **position reliability score** $`r_{\mathrm{pos}} \in [0, 1]`$ computed strictly from normal inter-cell separation $`d_{\mathrm{between}}`$, intra-cell spread $`d_{\mathrm{within}}`$, and directional coherence $`\bar{c}`$:

```math
\begin{aligned}
r_{\mathrm{raw}} &= \frac{d_{\mathrm{between}}}{d_{\mathrm{between}} + d_{\mathrm{within}}} \cdot \mathrm{clip}\left(\frac{\bar{c}}{0.30},\, 0,\, 1\right), \qquad r_{\mathrm{pos}} = \mathrm{clip}\left(\frac{r_{\mathrm{raw}} - 0.10}{0.50},\, 0,\, 1\right), \\
\alpha_{\mathrm{pos}} &= \min\bigl(0.85,\; 0.25\,r_{\mathrm{pos}}\bigr), \qquad d_{\mathrm{PAPR}} = (1 - \alpha_{\mathrm{pos}})\,d_{\mathrm{global}} + \alpha_{\mathrm{pos}}\,d_{\mathrm{cell}}.
\end{aligned}
```

---

### 1.5 DCR — Detail-Consistency Residual

A parameter-free high-frequency branch (`iad/model.py:detail_consistency`) compares $`3 \times 3`$ local high-pass residuals between normalized observed tokens $`\hat{t}`$ and reconstructed tokens $`\hat{r}`$ via channel-wise RMS:

```math
\begin{aligned}
t_{\mathrm{hi}} &= \hat{t} - \mathrm{AvgPool}_{3\times 3}^{\mathrm{safe}}(\hat{t}), \qquad r_{\mathrm{hi}} = \hat{r} - \mathrm{AvgPool}_{3\times 3}^{\mathrm{safe}}(\hat{r}), \\
s_{\mathrm{DCR}}(u, v) &= \sqrt{\frac{1}{C}\sum_{c=1}^{C}\bigl(t_{\mathrm{hi},c}(u,v) - r_{\mathrm{hi},c}(u,v)\bigr)^2}.
\end{aligned}
```

Added with weight $0.18$, DCR recovers thin scratches, micro-dots, burrs, and edge chips that would otherwise be attenuated on a $`32 \times 32`$ token grid.

---

### 1.6 PPMF — Peak-Preserving Multi-Scale Fusion & Pixel Score

Raw token-level scores combine reconstruction error, PAPR prototype distance, and DCR detail mismatch. Multi-scale average pooling across kernels $`k \in \{1, 3, 7\}`$ with weights $w = (0.65, 0.25, 0.10)$ suppresses noise, while a one-sided peak-preserving residual restores small defect peaks (`iad/model.py:AnomalyScorer`). All pooling uses **boundary-safe** reflect/replicate padding (never zero padding):

```math
\begin{aligned}
s_0 &= 0.7\bigl(1 - \cos(t, \widehat{t})\bigr) + 0.3\,d_{\mathrm{PAPR}} + 0.18\,s_{\mathrm{DCR}}, \\
\bar{s} &= \sum_{k \in \{1,3,7\}} w_k\,\mathrm{AvgPool}_{k\times k}^{\mathrm{safe}}(s_0), \\
s_{\mathrm{PPMF}} &= \bar{s} + 0.75\,\mathrm{ReLU}(s_0 - \bar{s}), \\
s_{\mathrm{final}} &= \mathcal{G}_{\sigma=0.8}\Bigl(\mathrm{Upsample}_{\mathrm{bicubic}}\bigl(s_{\mathrm{PPMF}} + 0.1\,\mathrm{ReLU}(s_{\mathrm{PPMF}} - \mathrm{AvgPool}_{5\times 5}^{\mathrm{safe}}(s_{\mathrm{PPMF}}))\bigr)\Bigr).
\end{aligned}
```

---

### 1.7 SRPC / RCIC — Normal-Only Per-Class Calibration

`fit_class_calibration()` (`iad/calibration.py`) fits pixel- and image-level calibration strictly on the normal training maps of each class ($n$ images):

- **SRPC (Spatial Robust Pixel Calibration)**: combines global quantile normalization ($`q_{50}`$, $`q_{99.5}`$) with per-pixel quantile maps ($`q_{50}(u,v)`$, $`q_{99}(u,v)`$) shrunk smoothly by sample count and position reliability — suppressing systematic feature-extractor hot corners while degrading safely for low-shot classes:

```math
\begin{aligned}
\alpha_{\mathrm{sp}} &= \mathrm{clip}\left(0.60 \cdot \max(r_{\mathrm{pos}},\, 0.15) \cdot \frac{n}{n + 20},\; 0,\; 0.85\right), \\
\tilde{s}_{\mathrm{global}} &= \left[\frac{s - q_{50}}{q_{99.5} - q_{50}}\right]_+, \qquad \tilde{s}_{\mathrm{local}}(u,v) = \left[\frac{s(u,v) - q_{50}(u,v)}{\max\bigl(q_{99}(u,v) - q_{50}(u,v),\; 0.25\,(q_{99.5} - q_{50})\bigr)}\right]_+, \\
\tilde{s}_{\mathrm{SRPC}} &= (1 - \alpha_{\mathrm{sp}})\,\tilde{s}_{\mathrm{global}} + \alpha_{\mathrm{sp}}\,\tilde{s}_{\mathrm{local}}.
\end{aligned}
```

- **RCIC (Robust Class-Normalized Image Calibration)**: computes a 7-D map descriptor $`d = [\text{mean}, \text{std}, q_{95}, q_{99}, \max, \text{top-}1\%, \text{top-}5\%]`$, z-normalizes it against normal training statistics, combines its RMS norm with the top-1% pixel mean, and applies robust quantile/MAD affine normalization so scores share a unified scale across all 30 categories:

```math
\begin{aligned}
S_{\mathrm{raw}} &= \mathrm{mean}\bigl(\mathrm{top\text{-}1\%}(\tilde{s}_{\mathrm{SRPC}})\bigr) + 0.25\,\sqrt{\frac{1}{7}\sum_{j=1}^{7} z_j^2}, \qquad z_j = \mathrm{clip}\left(\frac{d_j - \mu_j}{\sigma_j},\, -8,\, 20\right), \\
\tau_{\mathrm{scale}} &= \max\bigl(q_{99}^{\mathrm{im}} - q_{50}^{\mathrm{im}},\; 3 \times 1.4826 \cdot \mathrm{MAD}\bigr), \qquad S_{\mathrm{RCIC}} = \mathrm{clip}\left(\frac{S_{\mathrm{raw}} - q_{50}^{\mathrm{im}}}{\tau_{\mathrm{scale}}},\, -2,\, 30\right).
\end{aligned}
```

---

### 1.8 Inference & Outputs

`app/platform_infer.py` loads the packed model, optionally routes each image to its category via prototype similarity (`AutoCategory`: coarse cosine top-5 on class centroids, then max-sim top-70% mean), and writes:

| Output Artifact | Contents |
| :--- | :--- |
| `<image>.json` | Polygon annotations (`segmentation`, `score`, `type: "polygon"`), `[]` when clean |
| `pred/pred.json` | `{image_name: {anomaly_score, anomaly_map}}` for evaluation |
| `pred/pred_maps/test/<image>.npy` | Pixel anomaly map (`float32`, $[0, 1]$, original resolution) via $`p = 1 - e^{-\tilde{s}_{\mathrm{SRPC}}}`$ |
| `reasoning.log` | Strict platform protocol lines only (human diagnostics go to `reasoning_warnings.log`) |

Image scores are mapped via a numerically stable sigmoid. Defaults: `MinScore = 0.50`, `PixelThreshold = 1.00`, `MaxObjNum = 200`. Runs **CPU-only by default** (GPU enabled via `HIKAIC_FORCE_GPU=1` or `UseGPU: true` with automatic CPU fallback), and single-image failures are isolated so batches never abort.

---

## 2. Repository Layout

Mirrors the container filesystem so the `Dockerfile` builds directly:

```text
app/                           → /home/apps/ats-reasoning-tool/ (inference side)
├── start.sh                   platform entrypoint: sh start.sh /input/ /output/
├── platform_infer.py          inference driver (param.json, routing, outputs, protocol log)
├── runtime_backbone.py        offline DINOv2 loader + fixed projector
├── train.py                   → /root/train.py (training side, 5 stages)
└── iad/
    ├── model.py               LRNP, pseudo-anomaly, AnomalyScorer (DCR / PPMF)
    ├── prototypes.py          k-means prototypes, PAPR reliability
    ├── calibration.py         SRPC + RCIC
    └── utils.py               sincos-2D, Gaussian blur
ablation/                      controlled ablation harness (8 configs × 30 classes, 5 metrics)
docs/platform_reproduce_zh.md  full platform contract: mounts, param.json, log protocol, v35→v66 fixes
Dockerfile, Dockerfile_v66, requirements.txt
```

Files verified byte-identical to shipped image `zhejiang_ai_competition:hikrobot_comp_04_v66`:

| File | MD5 Checksum |
| :--- | :--- |
| `app/train.py` | `e27c22206f16ad8c5d59d38b9906b9bd` |
| `app/platform_infer.py` | `15f7d17ca8a4051960afc3dfbb265afa` |
| `app/start.sh` | `7d86472d11f83854603c959ef4bfa63e` |

### Deliberately Excluded Assets

| Asset | Reason | How to Obtain |
| :--- | :--- | :--- |
| 30-category dataset | Competition / third-party data (non-redistributable) | Organizer dataset; layout specified in `docs/platform_reproduce_zh.md` §2.1 |
| `weights/dinov2_vits14_pretrain.pth` | 84 MB binary checkpoint | Official DINOv2 release (SHA-256 prefix `b938bf1bc15cd2ec`) |
| `third_party/dinov2/` | Meta AI upstream source (Apache-2.0) | `git clone https://github.com/facebookresearch/dinov2 third_party/dinov2` |
| `model/output.bin` | 56 MB trained fallback artifact | Produced by `app/train.py` |
| Base Docker image | `pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime` | `docker pull` |

---

## 3. Reproduce

Stage the backbone source and weights prior to building the Docker image:

```bash
mkdir -p weights model
git clone https://github.com/facebookresearch/dinov2 third_party/dinov2
cp /path/to/dinov2_vits14_pretrain.pth weights/          # official DINOv2 release
cp /path/to/trained/output.bin model/output.bin          # optional baked fallback model
docker build -t unidino-ad:latest .

# Train (single class, OK images only) -> output/state.txt + output/output.bin
docker run --rm --gpus '"device=0"' \
  -v /path/to/train_input:/input -v /path/to/train_output:/output \
  --entrypoint /bin/bash unidino-ad:latest -c "cd ./root && python train.py"

# Infer
docker run --rm --runtime=nvidia \
  -v /path/to/test_input:/input -v /path/to/test_output:/output \
  unidino-ad:latest /bin/bash -c 'cd /home/apps/ats-reasoning-tool/ && sh start.sh /input/ /output/'
```

Expected platform training mount structure:

```text
/input/original/input_data/
├── param.json
└── images/train/[<category>/]*.png      # OK samples only (flat or per-category subdirs)
```

Every hyperparameter in §1 is configurable via environment variables (`IMAGE_SIZE`, `EPOCHS`, `BATCH_SIZE`, `LR`, `PROTO_K`, `POSITION_GRID`, `DETAIL_WEIGHT`, `MULTISCALE_KERNELS`, `PEAK_PRESERVE_STRENGTH`, `TRAIN_TIME_BUDGET`, etc. — see the top of `app/train.py`).

### Ablation Harness

```bash
cd ablation
bash run_parallel.sh 8                     # 8 GPUs, 30 categories round-robin
python run_ablation.py --dataset /path/to/dataset_root --classes cloth3 led --device cuda
python smoke_synth.py && python run_ablation.py --dataset ./_smoke_dataset --device cpu --epochs 2   # synthetic smoke test
```

---

## 4. Evaluation Protocol

- **P-AP / P-F1**: pixel scores across all test images of a class are pooled, then scored with `average_precision_score`; P-F1 is the threshold-optimal maximum over the PR curve.
- **I-AP / I-F1**: image-level AP and max-F1 computed within each category.
- **P-AUPRO**: 20 uniform thresholds swept per defective image; all `(fpr, pro)` pairs are merged, sorted, and integrated via `trapz`.
- **Preprocessing parity**: bilinear resize to $`448 \times 448`$, ImageNet normalization, bilinear upsampling of anomaly maps to original size, nearest-neighbor resize for ground-truth masks.

> [!NOTE]
> Negative-pixel subsampling and connected-component splitting with $`\mathrm{FPR} < 0.3`$ truncation from the official MVTec protocol are intentionally omitted so every row in this repository and the competition report shares one consistent ruler. Absolute numbers are therefore not directly comparable to published MVTec Table 1 figures.

---

## 5. Results

All metrics follow the team's final competition report, macro-averaged across all 30 categories.

### 5.1 Controlled Module Ablation

| Model / Configuration | P-AP ↑ | P-F1 ↑ | P-AUPRO ↑ | I-AP ↑ | I-F1 ↑ | Latency (ms) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | 0.4473 | 0.5646 | 0.8682 | 0.8601 | 0.8286 | 98.2 |
| w/o LRNP | 0.5111 | 0.6225 | 0.9071 | 0.9042 | 0.8798 | **89.1** |
| w/o PAPR | 0.5315 | 0.6432 | 0.9216 | 0.9132 | 0.8893 | 93.8 |
| w/o DCR | 0.5458 | 0.6563 | 0.9256 | 0.9192 | 0.8968 | 104.7 |
| w/o PPMF | 0.5397 | 0.6477 | 0.9241 | 0.9177 | 0.8982 | 104.6 |
| w/o SRPC | 0.5191 | 0.6322 | 0.9201 | 0.9112 | 0.8883 | 104.2 |
| w/o RCIC | 0.5512 | 0.6582 | 0.9315 | 0.9283 | 0.9022 | 105.4 |
| w/o Pseudo-Anomaly | 0.5316 | 0.6471 | 0.9236 | 0.9223 | 0.8924 | 107.9 |
| **Full Model (UniDINO-AD)** | **0.5602** | **0.6759** | **0.9422** | **0.9299** | **0.9063** | 108.2 |
| **$`\Delta`$ (Full $-$ Baseline)** | **+0.1129** | **+0.1113** | **+0.0740** | **+0.0698** | **+0.0777** | +10.0 |

Each `w/o` configuration removes exactly one module while preserving all v66 defaults (`ablation/abl/configs.py`). Features are extracted once and shared across all 8 configs; LRNP is re-seeded identically before construction; each config refits its own normal-only calibration.

<details>
<summary><strong>Ablation switch definitions (single source of truth in <code>ablation/abl/configs.py</code>)</strong></summary>

| Config | Switch Modified | Effect |
| :--- | :--- | :--- |
| `w/o LRNP` | `recon_weight=0, proto_weight=1, detail_weight=0`, LRNP skipped | Prototype-only fusion; DCR disabled |
| `w/o PAPR` | `position_weight=0` | `prototype_distance` uses global centers only |
| `w/o DCR` | `detail_weight=0` | High-frequency detail-consistency branch disabled |
| `w/o PPMF` | `multiscale_kernels=(1,)`, `peak_preserve_strength=0` | `_multiscale_fuse` becomes identity |
| `w/o SRPC` | `spatial_weight=0` | Pixel calibration retains global quantiles only |
| `w/o RCIC` | `image_center` / `image_scale` removed | Image score stays unnormalized |
| `w/o Pseudo-Anomaly` | `perturb_prob=0` | LRNP reconstructs clean tokens only |

</details>

---

### 5.2 Per-Category Breakdown (30 Categories)

**Highlights across the 30 industrial categories:**

- **Structured, rigid parts** (`button1` 0.9639 P-AP, `character_string` 0.8767, `battery_tab2` 0.8046) gain the most from PAPR + SRPC because spatial layout is highly informative.
- **Strong image-level detection**: 24/30 categories reach $`\ge 0.90`$ I-AP (`battery_piece`, `battery_tab2`, `ice_cream_stick`, `lunch_box_lid`, and `webbing` achieve `0.9999`).
- **Fine & textured hard tail** (`ceramic_wafer` 0.2717, `nameplate7` 0.2674, `work_piece7` 0.3322 P-AP): sub-patch defects span only a few $`32 \times 32`$ cells, motivating the DCR branch. `iron_lattice` is the sole category below `0.70` P-AUPRO due to periodic open-structure false positives.
- **Latency range**: `37.5 ms` (`character_string`) to `287.1 ms` (`ceramic_wafer`), averaging `108.2 ms`.

<details>
<summary><strong>Expand full 30-category results table (Macro Mean: P-AP 0.5602 · P-F1 0.6759 · P-AUPRO 0.9422 · I-AP 0.9299 · I-F1 0.9063)</strong></summary>

| Category | P-AP ↑ | P-F1 ↑ | P-AUPRO ↑ | I-AP ↑ | I-F1 ↑ | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `air_conditioner_filter` | 0.4713 | 0.6067 | 0.9274 | 0.7602 | 0.8306 | 55.8 |
| `battery_piece` | 0.8039 | 0.8391 | 0.9957 | 0.9999 | 0.9999 | 52.4 |
| `battery_tab2` | 0.8046 | 0.8429 | 0.9215 | 0.9999 | 0.9977 | 68.6 |
| `button1` | 0.9639 | 0.9771 | 0.9994 | 0.9973 | 0.9916 | 114.5 |
| `capacitor1` | 0.4226 | 0.5835 | 0.9392 | 0.9416 | 0.9116 | 41.8 |
| `capacitor3` | 0.5679 | 0.6752 | 0.9287 | 0.9934 | 0.9759 | 65.3 |
| `ceramic_wafer` | 0.2717 | 0.4167 | 0.9393 | 0.9498 | 0.9034 | 287.1 |
| `character_string` | 0.8767 | 0.9283 | 0.9397 | 0.9819 | 0.9377 | 37.5 |
| `chip1` | 0.5619 | 0.6871 | 0.9629 | 0.9362 | 0.9108 | 153.3 |
| `cloth3` | 0.7374 | 0.8463 | 0.9937 | 0.9984 | 0.9999 | 247.1 |
| `coffee_cup_lid1` | 0.3712 | 0.5119 | 0.9498 | 0.7914 | 0.7476 | 98.2 |
| `dumplings2` | 0.7909 | 0.8417 | 0.9147 | 0.9572 | 0.9173 | 86.2 |
| `ice_cream_stick` | 0.6057 | 0.7155 | 0.9626 | 0.9999 | 0.9875 | 77.2 |
| `infusion_bottle_bottom5` | 0.3931 | 0.5844 | 0.9783 | 0.8533 | 0.7771 | 72.2 |
| `infusion_pipe_interface2` | 0.3761 | 0.5242 | 0.8997 | 0.9645 | 0.9262 | 57.9 |
| `iron_lattice` | 0.5858 | 0.7095 | 0.6837 | 0.8614 | 0.8587 | 81.7 |
| `led` | 0.4597 | 0.6014 | 0.8979 | 0.9008 | 0.8491 | 47.1 |
| `lunch_box_lid` | 0.7682 | 0.8417 | 0.9651 | 0.9999 | 0.9959 | 165.3 |
| `nameplate7` | 0.2674 | 0.3928 | 0.8165 | 0.9867 | 0.9672 | 142.8 |
| `remote_control` | 0.5325 | 0.6578 | 0.9602 | 0.9482 | 0.8695 | 176.9 |
| `resistance13` | 0.4054 | 0.5822 | 0.9749 | 0.9092 | 0.9231 | 95.7 |
| `screw_thread` | 0.5775 | 0.7113 | 0.9645 | 0.9802 | 0.9452 | 132.3 |
| `silicon_piece1` | 0.6385 | 0.7067 | 0.9742 | 0.9456 | 0.8674 | 108.3 |
| `solar_panel` | 0.7648 | 0.8307 | 0.9766 | 0.9762 | 0.9172 | 43.6 |
| `spindle_top` | 0.3674 | 0.5356 | 0.9676 | 0.9413 | 0.8781 | 218.5 |
| `wafer2` | 0.4829 | 0.6368 | 0.9526 | 0.9972 | 0.9787 | 122.1 |
| `webbing` | 0.5328 | 0.6886 | 0.9839 | 0.9999 | 0.9974 | 88.9 |
| `work_piece12` | 0.4672 | 0.6301 | 0.9628 | 0.9001 | 0.8531 | 193.7 |
| `work_piece14` | 0.6049 | 0.6813 | 0.9999 | 0.7992 | 0.8192 | 63.4 |
| `work_piece7` | 0.3322 | 0.4884 | 0.9322 | 0.6255 | 0.6557 | 49.7 |
| **Macro Mean** | **0.5602** | **0.6759** | **0.9422** | **0.9299** | **0.9063** | **108.2** |

</details>

---

### 5.3 Frozen Backbone Comparison

Identical LRNP + PAPR + DCR + PPMF + SRPC/RCIC pipeline with only the frozen feature extractor swapped:

| Backbone | P-AP ↑ | P-F1 ↑ | P-AUPRO ↑ | I-AP ↑ | I-F1 ↑ | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours — DINOv2 ViT-S/14** | **0.5602** | **0.6759** | **0.9422** | **0.9299** | **0.9063** | 108.2 |
| DINOv2 ViT-B/14 | 0.4065 | 0.4652 | 0.7574 | 0.8744 | 0.8733 | 119.4 |
| DINOv2 ViT-L/14 | 0.3514 | 0.4284 | 0.7145 | 0.8049 | 0.8333 | 114.3 |
| DINO ViT-B/8 | 0.3273 | 0.3869 | 0.7473 | 0.8078 | 0.8443 | **99.5** |
| CLIP ViT-L/14 | 0.2667 | 0.3234 | 0.5717 | 0.8647 | 0.8596 | 114.8 |
| SAM ViT-B/16 | 0.2422 | 0.2997 | 0.6626 | 0.6795 | 0.7816 | 129.5 |
| MAE ViT-L/16 | 0.2172 | 0.2817 | 0.5893 | 0.7617 | 0.7916 | 108.7 |

Self-distilled DINOv2 representations substantially outperform MAE, CLIP, and SAM at patch-token granularity, and ViT-S/14 offers the strongest accuracy–regularization trade-off under fixed per-category compute budgets.

---

## 6. Engineering Notes Worth Stealing

Because the competition platform classifies any silent non-zero exit as an opaque *"image failed to start"*, substantial engineering went into **fail-safe protocol hardening**:

- **Log before anything can fail**: `log()` and `warn()` are defined before the first `mkdir`, and directory creation is guarded — fixing a v35 read-only mount `UnboundLocalError` crash (v66 fix, see `docs/platform_reproduce_zh.md` §5).
- **Never exit silently**: `start.sh` executes under `set -eu`; an unwritable `/output` still emits a `reasoning error` line before exiting `1`.
- **Guaranteed parseable training logs**: `state.txt` is initialized with Python stdlib *before* importing `torch`, ensuring even a broken environment yields `training error` + traceback + `finish mvbcnn training`.
- **Masked completion sentinel**: the platform's terminal completion token is guaranteed never to appear prematurely in logs.
- **Strict protocol vs. diagnostic separation**: `reasoning.log` contains strictly the three machine-parsed protocol line types; all human-readable diagnostics go to `reasoning_warnings.log`.
- **Graceful degradation ladder**: untrained LRNP $`\to`$ prototype-only scoring; prototype failure $`\to`$ plain $k$-means (`position_grid=1`); calibration failure $`\to`$ robust median/quantile fallback $`\to`$ identity stats; missing GPU $`\to`$ CPU; corrupt image $`\to`$ empty annotation + zero map while continuing the batch.
- **Device & tensor edge cases**: prototypes reside on CPU while tokens live on CUDA (`centers.to(tokens.device)` avoids silently skipping calibration); `torch.quantile` rejects FP16 and enforces a $`2^{32}`$ element cap, so statistics run in chunked FP32 with a median fallback.

---

## 7. 中文摘要

- **任务背景**：仅使用 OK（正常）样本完成 30 类工业产品的无监督缺陷**检测与像素级定位**，训练与推理全程离线，单类在 RTX 4090 上训练仅需 1–3 分钟。
- **核心方法**：冻结 DINOv2 ViT-S/14 提取 $`32 \times 32`$ 空间 patch token，并串联五大模块：
  1. **LRNP 低秩正常重构器**：Perceiver 瓶颈结构学习正常流形，配合批间矩形伪异常扰动（Pseudo-Anomaly）迫使网络将异常外观映射回正常，避免恒等映射退化；
  2. **PAPR 位置感知原型**：全局 $k=48$ + $`3 \times 3`$ 分格 $k=12$ 球面聚类，结合区域可分性与方向一致性自动计算位置可靠性 $`r_{\mathrm{pos}}`$；
  3. **DCR 高频细节残差**：无参数 $`3 \times 3`$ 局部高通 RMS 残差，有效找回细划痕、毛刺与边缘微缺；
  4. **PPMF 保峰多尺度融合**：边界安全池化 + 单边 $`\mathrm{ReLU}`$ 保峰修正 + 局部对比度增强；
  5. **SRPC / RCIC 逐类双级校准**：仅用正常训练图拟合像素级空间分位数收缩校准与图像级鲁棒仿射校准，使 30 个工业类别共享统一判定尺度。
- **实验结果**：30 类宏平均达到 **P-AP 0.5602 / P-F1 0.6759 / P-AUPRO 0.9422 / I-AP 0.9299 / I-F1 0.9063**，较 Baseline 分别提升 **+0.1129 / +0.1113 / +0.0740 / +0.0698 / +0.0777**；骨干对比中 DINOv2 ViT-S/14 显著优于 ViT-B/L、CLIP、MAE、SAM 与 DINO。
- **工程特性**：通过「日志先行、绝不静默退出、逐级降级」三套工程约束深度适配主办方平台协议（详见 §6 与 `docs/platform_reproduce_zh.md`）。
- **未包含资产**：赛题数据集、DINOv2 权重与源码、`output.bin` 产物（获取与构建方式见 §2–§3）。

---

## 8. Credits & Attribution

- **Backbone**: [DINOv2](https://github.com/facebookresearch/dinov2) (Meta AI, Apache-2.0) — Oquab *et al.*, 2023.
- **Feature-distillation context**: [Momentum Teacher](https://arxiv.org/abs/1705.07391) (ICCV 2017).

This repository corresponds to the competition submission of team account `hikrobot_comp_04`. The dataset and evaluation platform belong to the competition organizer and are not redistributed here.

