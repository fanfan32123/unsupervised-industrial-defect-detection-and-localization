# Unsupervised Industrial Defect Detection and Localization

**UniDINO-AD** — normal-only (unsupervised) defect detection *and* pixel-level localization for 30 industrial
product categories, shipped as a fully offline Docker image for the HikRobot AI training platform
(Zhejiang AI Competition 2026, algorithm type `103` — unsupervised segmentation).

The model sees **only OK (defect-free) images** during training. No defect images, no pixel labels, no
fine-tuning of the backbone. Per-category training takes **1–3 minutes** on a single RTX 4090 and inference
runs offline with no network access.

```
OK images (train)  ──►  frozen DINOv2 ViT-S/14  ──►  32×32×384 token map
                                                      │
                    ┌─────────────────────────────────┼─────────────────────────────────┐
                    ▼                                 ▼                                 ▼
        LRNP low-rank reconstruct           normal prototypes (k-NN)          high-freq detail residual
        "what should this token look       "has this appearance been
             like on a good part?"          seen anywhere in this class?"      (DCR)
                    └───────────────┬─────────────────┘─────────────────────────────────┘
                                    ▼
             PPMF multi-scale peak-preserving fusion  ──►  SRPC pixel calibration
                                    ▼                              ▼
                        pixel anomaly map  ──────────►  RCIC class-normalized image score
```

---

## 1. Method

Five cooperating modules on top of a frozen self-supervised backbone. Each one is ablated in [§5](#5-results).

### 1.1 Frozen feature extractor

| item | value |
| --- | --- |
| backbone | DINOv2 **ViT-S/14**, all parameters frozen (`requires_grad_(False)`, `eval()`) |
| input | RGB → `PIL.Image.resize((448, 448), BICUBIC)` → /255 → ImageNet mean/std |
| tokens | `get_intermediate_layers(n=4, reshape=True, norm=True)` → last 4 blocks, each `32×32×384` |
| fusion | layer-weighted mean with weights `1,2,3,4` normalized, each layer L2-normalized first |
| projector | `FixedFeatureProjector`: deterministic QR-orthogonalized random projection, 384→384 (identity here), **never trained** |
| precision | fp16 `autocast`, forward-only; features cached on host as fp16 |

Patch tokens (not the CLS token) are the unit of scoring, so localisation is native rather than
projected back from a global embedding. `app/runtime_backbone.py`.

### 1.2 LRNP — Low-Rank Normality Reconstructor

A Perceiver-style latent bottleneck that learns the **manifold of normal tokens** and answers
"what *should* this patch look like?" (`iad/model.py:LowRankNormalityReconstructor`).

- 64 learnable latents × 384, 2 latent blocks (self-attn + FFN), 8 heads, MLP ratio 4, dropout 0.1
- class embedding is added to the latents and to the output queries → one network serves all categories
- output queries are fixed sin/cos 2-D positional embeddings, so the reconstruction lands back on the
  exact `32×32` token grid
- training: AdamW `lr=2e-4`, `wd=1e-4`, 18 epochs, batch 16, `CosineAnnealingWarmRestarts(T_0=6)`,
  grad-norm clip 5.0, bf16 AMP (falls back to fp32, never bare fp16), `seed=3407`
- loss: `mean(top-70% of (1 − cos(target, rec) + 0.5·smoothL1))` — the hardest 30 % of tokens are dropped
- robustness: batch size is probed 16→1 on OOM; a `TRAIN_TIME_BUDGET=1800 s` guard stops at the epoch
  boundary and keeps the best weights seen so far

### 1.3 Pseudo-Anomaly — self-supervised rectangular perturbation

Training LRNP to reconstruct its own input lets it learn the identity map, which carries no defect
signal. Instead, with probability `0.55` a rectangle covering `20 %` of the token grid is overwritten
with a patch taken from **another image in the batch** plus `N(0, 0.05²)` noise, and the target stays the
**original clean tokens** (`iad/model.py:rectangular_perturb`, `train.py:753`). The network therefore learns
*map anything that looks wrong back to normal*, which is exactly the anomaly signal.

### 1.4 PAPR — Position-Aware Prototypes

`build_prototypes()` runs k-means over the normal tokens of each class:

- global set: `k=48`, up to 30 000 sampled tokens/class, 768 tokens per image, 12 Lloyd iterations
- positional sets: the token grid is split into a `3×3` layout, `k=12` centres per cell
- each class gets a **reliability** score = between-cell separation ÷ (between + within-cell spread),
  damped by directional coherence and rescaled to `[0, 1]`

Structured parts (a bottle bottom, a connector) have position-dependent appearance; translation-invariant
textures (cloth, webbing) do not. Reliability gates how much of the distance comes from cell-specific
prototypes: `α = min(0.85, 0.25 · reliability)`, blended against the global nearest-centre distance.

### 1.5 DCR — Detail-Consistency Residual

`observed − blur(observed)` vs `reconstructed − blur(reconstructed)` (3×3), taken as an RMS over channels and
added with weight `0.18`. Parameter-free, and it recovers thin scratches, dots, burrs and edge chips that a
`32×32` token map would otherwise dilute (`iad/model.py:detail_consistency`).

### 1.6 PPMF — Peak-Preserving Multi-scale Fusion + pixel score

Pixel map before fusion: `s = 0.7·(1 − cos(token, rec)) + 0.3·prototype_distance` (plus the DCR term).
Multi-scale pooling with kernels `(1, 3, 7)` and weights `(0.65, 0.25, 0.1)` denoises the map but would also
average away exactly the small peaks that matter, so a one-sided correction restores them:
`fused += 0.75 · relu(x − fused)`. All pooling is **boundary-safe** (reflect / replicate padding, never zero
padding), then a local-contrast term (`0.1·relu(x − local)`) and a bicubic upsample + Gaussian blur (σ=0.8)
produce the final map (`iad/model.py:AnomalyScorer`).

### 1.7 SRPC / RCIC — per-class calibration, fitted on OK images only

`fit_class_calibration()` summarises the anomaly maps of the **training** images of each class:

- **SRPC (spatial)**: per-pixel `q50` centre and `q99−q50` scale maps, shrunk toward the global statistics by
  `α = 0.6 · max(reliability, 0.15) · n/(n+20)` — so a class with 8 OK images gets almost no spatial
  correction and one with 500 gets most of it. Guards against the systematic hot corners that every
  feature extractor has.
- **RCIC (image level)**: the image score is `mean(top-1 % of pixels) + 0.25 · ‖z‖` over a 7-D map descriptor
  (`mean, std, q95, q99, max, mean top-1 %, mean top-5 %`), z-normalised by the class descriptor statistics,
  then affinely normalised by the class's own train-good score distribution
  (`centre = q50`, `scale = max(q99 − q50, 3 · 1.4826 · MAD)`). This is what makes a 0.7 on a screw
  comparable to a 0.7 on a solar panel — and a single global threshold usable across 30 categories.

### 1.8 Inference

`app/platform_infer.py` loads the packed model, optionally routes each image to one of the trained
categories by prototype similarity (`AutoCategory`: coarse cosine top-5 on class centroids, then max-sim
top-70 % mean), and emits:

| output | content |
| --- | --- |
| `<image>.json` | polygon annotations (`segmentation`, `score`, `type: "polygon"`), `[]` when clean |
| `pred/pred.json` | `{image_name: {anomaly_score, anomaly_map}}` for metric computation |
| `pred/pred_maps/test/<image>.npy` | pixel anomaly map, float32, `[0, 1]`, original image size, via `1 − e^{−x}` |
| `reasoning.log` | platform protocol lines only; diagnostics go to `reasoning_warnings.log` |

Image score is squashed with a numerically stable sigmoid. Defaults: `MinScore 0.50`, `PixelThreshold 1.00`,
`MaxObjNum 200`. Runs **CPU-only by default** (GPU via `HIKAIC_FORCE_GPU=1` or `UseGPU: true`, with automatic
fallback to CPU if CUDA is unavailable), and a failure on one image cannot abort the batch.

---

## 2. Repository layout

The repository mirrors the file layout **inside the image**, so the Dockerfile works unchanged.

```
app/                      → /home/apps/ats-reasoning-tool/   (inference side)
├── start.sh              platform entrypoint: sh start.sh /input/ /output/
├── platform_infer.py     inference driver (param.json parsing, routing, outputs, protocol log)
├── runtime_backbone.py   offline DINOv2 loader + fixed projector
├── train.py              → /root/train.py                   (training side, 5 stages)
└── iad/
    ├── model.py          LRNP, pseudo-anomaly, AnomalyScorer (DCR / PPMF)
    ├── prototypes.py     k-means prototypes, PAPR reliability
    ├── calibration.py    SRPC + RCIC
    └── utils.py          sincos-2D, Gaussian blur
ablation/                 controlled ablation harness (8 configs × 30 classes, 5 metrics)
docs/platform_reproduce_zh.md  full platform contract: mount layout, param.json, log protocol, v35→v66 changes
Dockerfile, Dockerfile_v66, requirements.txt
```

Files verified byte-identical to the shipped image `zhejiang_ai_competition:hikrobot_comp_04_v66`:

| file | md5 |
| --- | --- |
| `app/train.py` | `e27c22206f16ad8c5d59d38b9906b9bd` |
| `app/platform_infer.py` | `15f7d17ca8a4051960afc3dfbb265afa` |
| `app/start.sh` | `7d86472d11f83854603c959ef4bfa63e` |

### What is deliberately **not** in this repository

| item | why | how to get it |
| --- | --- | --- |
| the 30-category dataset | competition / third-party data, not redistributable | organizer dataset; expected layout in `docs/` §2.1 |
| `weights/dinov2_vits14_pretrain.pth` | 84 MB binary | official DINOv2 release, sha256 starts `b938bf1bc15cd2ec` |
| `third_party/dinov2/` | Meta's source, Apache-2.0 | `git clone https://github.com/facebookresearch/dinov2 third_party/dinov2` |
| `model/output.bin` | 56 MB trained model (demo fallback baked in the image) | produced by `app/train.py` |
| base image layers | `pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime` | `docker pull` |

---

## 3. Reproduce

Weights and the fallback model are `COPY`ed into the image, so they must be present before the build:

```bash
mkdir -p weights model
git clone https://github.com/facebookresearch/dinov2 third_party/dinov2
cp /path/to/dinov2_vits14_pretrain.pth weights/          # from the official DINOv2 release
cp /path/to/trained/output.bin model/output.bin           # optional: baked fallback model
docker build -t unidino-ad:latest .

# train (single class, OK images only)  -> output/state.txt + output/output.bin
docker run --rm --gpus '"device=0"' \
  -v /path/to/train_input:/input -v /path/to/train_output:/output \
  --entrypoint /bin/bash unidino-ad:latest -c "cd ./root && python train.py"

# infer
docker run --rm --runtime=nvidia \
  -v /path/to/test_input:/input -v /path/to/test_output:/output \
  unidino-ad:latest /bin/bash -c 'cd /home/apps/ats-reasoning-tool/ && sh start.sh /input/ /output/'
```

Training input layout that the platform mounts:

```
/input/original/input_data/
├── param.json
└── images/train/[<category>/]*.png      # normal samples only; flat or per-category subdirs
```

Every hyper-parameter in §1 is an environment variable with the default shown above
(`IMAGE_SIZE`, `EPOCHS`, `BATCH_SIZE`, `LR`, `PROTO_K`, `POSITION_GRID`, `DETAIL_WEIGHT`,
`MULTISCALE_KERNELS`, `PEAK_PRESERVE_STRENGTH`, `TRAIN_TIME_BUDGET`, … — full list at the top of
`app/train.py`).

Ablation harness:

```bash
cd ablation
bash run_parallel.sh 8                     # 8 GPUs, 30 categories round-robin
python run_ablation.py --dataset /path/to/dataset_root --classes cloth3 led --device cuda
python smoke_synth.py && python run_ablation.py --dataset ./_smoke_dataset --device cpu --epochs 2   # no data needed
```

---

## 4. Evaluation protocol

- **P-AP / P-F1**: pixel scores of all test images of a class are **pooled**, then `average_precision_score`;
  F1 is the maximum over the PR curve (threshold-optimal, not 0.5).
- **I-AP / I-F1**: image-level AP and max-F1 computed **within** each class.
- **P-AUPRO**: for each defective image 20 uniform thresholds are swept, all `(fpr, pro)` points are merged
  and sorted, then integrated with `trapz`.
- Preprocessing mirrors inference: bilinear resize to 448, ImageNet normalisation, anomaly map upsampled to
  the original size bilinearly, GT resized with nearest neighbour.

Compared with the official MVTec protocol, negative-pixel subsampling and connected-component region
splitting with `fpr < 0.3` truncation are **not** applied — deliberately, so all rows in this repository and
in the competition report share one ruler. Numbers here are therefore not directly comparable to published
MVTec table-1 results.

---

## 5. Results

All numbers below follow the team's final competition report. Metrics are macro-averaged over the
30 categories; `Δ` in the last row is `Full − Baseline`.

### 5.1 Ablation against the baseline

| model / config | P-AP ↑ | P-F1 ↑ | P-AUPRO ↑ | I-AP ↑ | I-F1 ↑ | latency ms ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.4473 | 0.5646 | 0.8682 | 0.8601 | 0.8286 | 98.2 |
| w/o LRNP | 0.5111 | 0.6225 | 0.9071 | 0.9042 | 0.8798 | 89.1 |
| w/o PAPR | 0.5315 | 0.6432 | 0.9216 | 0.9132 | 0.8893 | 93.8 |
| w/o DCR | 0.5458 | 0.6563 | 0.9256 | 0.9192 | 0.8968 | 104.7 |
| w/o PPMF | 0.5397 | 0.6477 | 0.9241 | 0.9177 | 0.8982 | 104.6 |
| w/o SRPC | 0.5191 | 0.6322 | 0.9201 | 0.9112 | 0.8883 | 104.2 |
| w/o RCIC | 0.5512 | 0.6582 | 0.9315 | 0.9283 | 0.9022 | 105.4 |
| w/o Pseudo-Anomaly | 0.5316 | 0.6471 | 0.9236 | 0.9223 | 0.8924 | 107.9 |
| **Full Model** | **0.5602** | **0.6759** | **0.9422** | **0.9299** | **0.9063** | 108.2 |
| Full − Baseline | **+0.1129** | **+0.1113** | **+0.0740** | **+0.0698** | **+0.0777** | +10.0 |

Each `w/o` row removes exactly one module and keeps the v66 defaults for everything else
(`ablation/abl/configs.py` is the single source of those switches):

| config | the one switch that changes | where it takes effect |
| --- | --- | --- |
| w/o LRNP | `recon_weight=0, proto_weight=1, detail_weight=0`, LRNP not trained | main fusion + DCR |
| w/o PAPR | `position_weight=0` | `prototype_distance` returns global distance only |
| w/o DCR | `detail_weight=0` | detail-consistency branch skipped |
| w/o PPMF | `multiscale_kernels=(1,)`, `peak_preserve_strength=0` | `_multiscale_fuse` returns input |
| w/o SRPC | `spatial_weight=0` | calibration keeps only global quantiles |
| w/o RCIC | `image_center` / `image_scale` dropped from stats | image score stays un-normalised |
| w/o Pseudo-Anomaly | `perturb_prob=0` | LRNP self-reconstructs clean tokens only |

Notes on the controlled-variable setup: features are extracted once and shared by all 8 configs; LRNP is
re-seeded before construction so the perturbation-on and perturbation-off variants start from elementwise
identical weights; each config refits **its own** calibration rather than toggling a switch on Full's
calibration.

### 5.2 Full model, 30 categories

| category | P-AP | P-F1 | P-AUPRO | I-AP | I-F1 | ms |
| --- | --- | --- | --- | --- | --- | --- |
| air_conditioner_filter | 0.4713 | 0.6067 | 0.9274 | 0.7602 | 0.8306 | 55.8 |
| battery_piece | 0.8039 | 0.8391 | 0.9957 | 0.9999 | 0.9999 | 52.4 |
| battery_tab2 | 0.8046 | 0.8429 | 0.9215 | 0.9999 | 0.9977 | 68.6 |
| button1 | 0.9639 | 0.9771 | 0.9994 | 0.9973 | 0.9916 | 114.5 |
| capacitor1 | 0.4226 | 0.5835 | 0.9392 | 0.9416 | 0.9116 | 41.8 |
| capacitor3 | 0.5679 | 0.6752 | 0.9287 | 0.9934 | 0.9759 | 65.3 |
| ceramic_wafer | 0.2717 | 0.4167 | 0.9393 | 0.9498 | 0.9034 | 287.1 |
| character_string | 0.8767 | 0.9283 | 0.9397 | 0.9819 | 0.9377 | 37.5 |
| chip1 | 0.5619 | 0.6871 | 0.9629 | 0.9362 | 0.9108 | 153.3 |
| cloth3 | 0.7374 | 0.8463 | 0.9937 | 0.9984 | 0.9999 | 247.1 |
| coffee_cup_lid1 | 0.3712 | 0.5119 | 0.9498 | 0.7914 | 0.7476 | 98.2 |
| dumplings2 | 0.7909 | 0.8417 | 0.9147 | 0.9572 | 0.9173 | 86.2 |
| ice_cream_stick | 0.6057 | 0.7155 | 0.9626 | 0.9999 | 0.9875 | 77.2 |
| infusion_bottle_bottom5 | 0.3931 | 0.5844 | 0.9783 | 0.8533 | 0.7771 | 72.2 |
| infusion_pipe_interface2 | 0.3761 | 0.5242 | 0.8997 | 0.9645 | 0.9262 | 57.9 |
| iron_lattice | 0.5858 | 0.7095 | 0.6837 | 0.8614 | 0.8587 | 81.7 |
| led | 0.4597 | 0.6014 | 0.8979 | 0.9008 | 0.8491 | 47.1 |
| lunch_box_lid | 0.7682 | 0.8417 | 0.9651 | 0.9999 | 0.9959 | 165.3 |
| nameplate7 | 0.2674 | 0.3928 | 0.8165 | 0.9867 | 0.9672 | 142.8 |
| remote_control | 0.5325 | 0.6578 | 0.9602 | 0.9482 | 0.8695 | 176.9 |
| resistance13 | 0.4054 | 0.5822 | 0.9749 | 0.9092 | 0.9231 | 95.7 |
| screw_thread | 0.5775 | 0.7113 | 0.9645 | 0.9802 | 0.9452 | 132.3 |
| silicon_piece1 | 0.6385 | 0.7067 | 0.9742 | 0.9456 | 0.8674 | 108.3 |
| solar_panel | 0.7648 | 0.8307 | 0.9766 | 0.9762 | 0.9172 | 43.6 |
| spindle_top | 0.3674 | 0.5356 | 0.9676 | 0.9413 | 0.8781 | 218.5 |
| wafer2 | 0.4829 | 0.6368 | 0.9526 | 0.9972 | 0.9787 | 122.1 |
| webbing | 0.5328 | 0.6886 | 0.9839 | 0.9999 | 0.9974 | 88.9 |
| work_piece12 | 0.4672 | 0.6301 | 0.9628 | 0.9001 | 0.8531 | 193.7 |
| work_piece14 | 0.6049 | 0.6813 | 0.9999 | 0.7992 | 0.8192 | 63.4 |
| work_piece7 | 0.3322 | 0.4884 | 0.9322 | 0.6255 | 0.6557 | 49.7 |
| **macro mean** | **0.5602** | **0.6759** | **0.9422** | **0.9299** | **0.9063** | **108.2** |

Where the model behaves as designed:

- **Rigid, well-structured parts** (`button1` 0.9639 P-AP, `character_string` 0.8767, `battery_tab2` 0.8046)
  benefit most from PAPR + SRPC — position is informative there, so both the positional prototypes and the
  per-pixel quantile maps do real work.
- **Image-level detection is strong across the board** (24/30 categories at or above 0.90 I-AP;
  `battery_piece`, `battery_tab2`, `ice_cream_stick`, `lunch_box_lid`, `webbing` at 0.9999).
- **Fine or texture-like surfaces are the hard tail** (`ceramic_wafer` 0.2717, `nameplate7` 0.2674,
  `work_piece7` 0.3322 P-AP): on 32×32 tokens a sub-patch defect occupies a handful of cells, which is what
  the DCR branch exists for. `iron_lattice` is the only category below 0.7 P-AUPRO — its periodic open
  structure makes the false-positive tail position-dependent.
- Per-category latency spans 37.5 ms (`character_string`) to 287.1 ms (`ceramic_wafer`).

### 5.3 Backbone comparison

The same LRNP + prototypes + calibration pipeline, only the frozen feature extractor swapped:

| backbone | P-AP | P-F1 | P-AUPRO | I-AP | I-F1 | ms |
| --- | --- | --- | --- | --- | --- | --- |
| **ours — DINOv2 ViT-S/14** | **0.5602** | **0.6759** | **0.9422** | **0.9299** | **0.9063** | 108.2 |
| DINOv2 ViT-B/14 | 0.4065 | 0.4652 | 0.7574 | 0.8744 | 0.8733 | 119.4 |
| CLIP ViT-L/14 | 0.2667 | 0.3234 | 0.5717 | 0.8647 | 0.8596 | 114.8 |
| MAE ViT-L/16 | 0.2172 | 0.2817 | 0.5893 | 0.7617 | 0.7916 | 108.7 |
| SAM ViT-B/16 | 0.2422 | 0.2997 | 0.6626 | 0.6795 | 0.7816 | 129.5 |
| DINO ViT-B/8 | 0.3273 | 0.3869 | 0.7473 | 0.8078 | 0.8443 | 99.5 |
| DINOv2 ViT-L/14 | 0.3514 | 0.4284 | 0.7145 | 0.8049 | 0.8333 | 114.3 |

DINOv2 self-distillation beats weaker pixel-level structure (MAE, CLIP) at the patch-token granularity that
localisation needs, and the smallest ViT is the best trade-off here: for a fixed budget the per-category
calibration and prototype coverage matter more than backbone capacity.

---

## 6. Engineering notes worth stealing

The image was accepted by a platform that reports a bare non-zero exit as "image failed to start", so a
considerable part of the code is protocol hardening rather than modelling:

- **Log before anything can fail**: `log()` / `warn()` are defined before the first `mkdir`, and directory
  creation is wrapped, because in v35 a read-only mount raised `UnboundLocalError` → container crash →
  platform reported "image start failure" with no diagnostics at all (v66 fix, `docs/` §5).
- **Never exit silently**: `start.sh` runs under `set -eu`; if `/output` is unwritable it now writes a
  `reasoning error` line and exits 1 instead of disappearing, which is what the platform's
  "no log output from background process" check needs.
- **A training run must always produce a parseable log**: `state.txt` is created with the standard library
  before `torch` is even imported, so a broken environment still yields
  `training error` + traceback + `finish mvbcnn training`.
- **Masked completion token**: the required sentinel string never appears earlier in the log than the real end.
- **Protocol vs diagnosis separation**: `reasoning.log` carries only the 3 protocol line types; everything
  human-readable goes to `reasoning_warnings.log`, because the platform parses the former.
- **Degradation ladder, not failure**: LRNP untrained → prototype-only branch; prototype build raised →
  plain k-means with `position_grid=1`; calibration per class failed → robust median/quantile fit → identity
  stats; GPU missing → CPU; corrupt image → empty annotation + zero map, batch continues.
- **Device traps**: prototypes are stored on CPU while tokens are on CUDA — `centers.to(tokens.device)`
  before the matmul, otherwise calibration silently skips 124/124 images; `torch.quantile` refuses fp16 and
  has a 2³² element limit, so statistics are computed in fp32 in chunks with a median-based fallback.

---

## 7. 中文摘要

- **任务**：只用 OK 样本做无监督工业缺陷**检测 + 像素级定位**，30 个类别，训练/推理全程离线，单类训练 1–3 分钟。
- **方法**：冻结 DINOv2 ViT-S/14 取 32×32 patch token → ① LRNP 低秩 Perceiver 重构器学"正常外观"，训练时用
  批间矩形伪异常扰动把它逼成"映射回正常"而不是恒等；② PAPR 位置感知原型（全局 k=48 + 3×3 分格 k=12，用
  区域可分性算 reliability 决定信任多少位置先验）；③ DCR 高频细节残差补细划痕/毛刺；④ PPMF 多尺度保峰融合
  （边界安全池化 + 单边 relu 保峰）；⑤ SRPC/RCIC 只用训练集正常图拟合逐类像素与图像级校准，使 30 个类别的
  分数共享一把尺子。
- **结果**：30 类宏平均 P-AP 0.5602 / P-F1 0.6759 / P-AUPRO 0.9422 / I-AP 0.9299 / I-F1 0.9063；相对 Baseline
  分别 +0.1129 / +0.1113 / +0.0744 / +0.0698 / +0.0777。骨干对比中 ViT-S/14 优于 ViT-B/L、CLIP、MAE、SAM、DINO。
- **工程**：镜像通过"日志先行、绝不静默退出、逐级降级"三套约束适配主办方平台协议，细节见 §6 与
  `docs/platform_reproduce_zh.md`。
- **未包含**：数据集、DINOv2 权重与源码、训练产物 `output.bin`（原因与获取方式见 §2）。

---

## 8. Citation / credit

Backbone: [DINOv2](https://github.com/facebookresearch/dinov2) (Meta AI, Apache-2.0) — Oquab et al., 2023.
Feature-distillation context: [Momentum Teacher](https://arxiv.org/abs/1705.07391) (ICCV 2017).

This repository is the competition submission of team account `hikrobot_comp_04`. The dataset and the
evaluation platform belong to the organizer and are not redistributed here.
