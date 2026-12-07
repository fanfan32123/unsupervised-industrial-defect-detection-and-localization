# Target: organizer Ubuntu 22.04 / RTX 4090 / driver 570.
# CUDA 11.8 follows the organizer's "recommended CUDA V11".
FROM pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_MODULE_LOADING=LAZY

WORKDIR /home/apps/ats-reasoning-tool

COPY requirements.txt /tmp/requirements.txt
# Use a domestic mirror: direct pypi.org downloads inside the build container
# were timing out mid-transfer (numpy/opencv), which broke the build randomly.
RUN python -m pip install --no-cache-dir \
      -i https://pypi.tuna.tsinghua.edu.cn/simple \
      --trusted-host pypi.tuna.tsinghua.edu.cn \
      --timeout 180 --retries 10 \
      -r /tmp/requirements.txt

# ---------------------------------------------------------------------
# Inference side: /home/apps/ats-reasoning-tool
#   platform entrypoint (fixed): cd /home/apps/ats-reasoning-tool && sh start.sh /input/ /output/
# ---------------------------------------------------------------------
COPY app/ /home/apps/ats-reasoning-tool/
COPY third_party/dinov2/ /home/apps/ats-reasoning-tool/third_party/dinov2/
COPY weights/dinov2_vits14_pretrain.pth /home/apps/ats-reasoning-tool/weights/dinov2_vits14_pretrain.pth
# Baked fallback model. At runtime param.json modelPath wins; this is only the fallback.
COPY model/output.bin /home/apps/ats-reasoning-tool/model/output.bin

# 复现说明（不影响训练/推理代码，仅作文档）。放在镜像根目录 /README.md。
COPY README.md /README.md

# ---------------------------------------------------------------------
# Training side: /root
#   platform entrypoint (fixed): cd ./root && python train.py
#   train.py reuses the inference package via APP_ROOT, so the same
#   backbone/projector/reconstructor code path is shared (single source of truth).
# ---------------------------------------------------------------------
RUN mkdir -p /root/_work
COPY app/train.py /root/train.py

# The organizer's training command is exactly `cd ./root && python train.py`, and it is
# executed with the image's WORKDIR as the starting directory (their `docker run` does not
# pass --workdir). With WORKDIR=/home/apps/ats-reasoning-tool, `./root` resolved to
# /home/apps/ats-reasoning-tool/root, which does not exist -> the container died with
#   /bin/bash: line 1: cd: ./root: No such file or directory
# which the platform reports as "训练时算法错误".
# Fix: end on WORKDIR=/ so ./root resolves to /root, and keep a ./root symlink inside the
# app dir so the same command also works if the runner overrides the working directory.
WORKDIR /
RUN ln -sfn /root /home/apps/ats-reasoning-tool/root

ENV APP_ROOT=/home/apps/ats-reasoning-tool \
    PYTHONPATH=/home/apps/ats-reasoning-tool:/root

RUN chmod +x /home/apps/ats-reasoning-tool/start.sh && \
    python -c "import torch, cv2, numpy, PIL; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cv2', cv2.__version__)" && \
    python -c "import sys; sys.path.insert(0,'/home/apps/ats-reasoning-tool'); \
import runtime_backbone, iad.model, iad.calibration, iad.prototypes; \
print('runtime modules import OK')" && \
    python -c "import ast; ast.parse(open('/root/train.py', encoding='utf-8').read()); print('train.py syntax OK')" && \
    python -c "import ast; ast.parse(open('/home/apps/ats-reasoning-tool/platform_infer.py', encoding='utf-8').read()); print('platform_infer.py syntax OK')" && \
    python -c "import sys; sys.path.insert(0, '/root'); import train; \
print('train.py import OK | INPUT_DIR=%s (via %s)' % (train.INPUT_DIR, train.INPUT_DIR_SOURCE))" && \
    python -c "import sys, torch; sys.path.insert(0, '/root'); import train; \
s = train.default_calibration_stats(); \
assert len(s['desc_mean']) == 7 and len(s['desc_std']) == 7, 'desc stats must be 7-D for map_descriptor'; \
maps = [torch.rand(8, 8) for _ in range(3)]; \
r = train._robust_fit_one_class(maps, 0.01, 0.25); \
assert len(r['desc_mean']) == 7 and r['image_scale'] > 0, 'robust fallback calibration broken'; \
assert 'spatial_center' not in r, 'spatial_center must be absent (prepare_calibration cannot take None)'; \
assert train._is_oom(RuntimeError('CUDA out of memory. Tried to allocate')) is True and train._is_oom(ValueError('shape')) is False; \
print('train.py fallback helpers OK')" && \
    python /home/apps/ats-reasoning-tool/platform_infer.py --help >/dev/null && \
    echo 'platform_infer.py argparse OK' && \
    sh -c 'cd ./root && test -f train.py' && \
    sh -c 'cd /home/apps/ats-reasoning-tool && cd ./root && test -f train.py' && \
    sh -n /home/apps/ats-reasoning-tool/start.sh && \
    echo 'platform entrypoints verified (cd ./root, sh start.sh)'

CMD ["/bin/bash", "-lc", "cd /home/apps/ats-reasoning-tool && sh start.sh /input/ /output/"]
