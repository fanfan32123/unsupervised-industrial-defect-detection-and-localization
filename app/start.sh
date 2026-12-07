#!/bin/sh
# Organizer inference entrypoint.
# The platform invokes this as:  sh start.sh /input/ /output/
# /bin/sh is dash on Ubuntu, so this script MUST stay POSIX-only.
# NOTE: `set -euo pipefail` (bash-only) used to abort instantly here with
#       "start.sh: 2: set: Illegal option -o pipefail" and the container exited
#       with code 2, producing no output at all.
set -eu

INPUT_DIR="${1:-/input/}"
OUTPUT_DIR="${2:-/output/}"
APP_DIR=/home/apps/ats-reasoning-tool
ENTRY="$APP_DIR/platform_infer.py"
LOG="$OUTPUT_DIR/reasoning.log"

# v66 加固: /output 挂载只读/权限异常时，v35 会因 set -eu 直接静默退出，
# 平台看到的就是「后台未输出日志」。这里先尝试建目录+写日志，
# 失败则至少把错误打到 stdout（容器日志可回采），再按错误码退出，
# 而不是什么都不留。
if ! mkdir -p "$OUTPUT_DIR" 2>/dev/null; then
    echo "reasoning error, code=0x80100000, message=cannot create output dir: $OUTPUT_DIR" >&2
    exit 1
fi

# 先建出空日志文件: 即使 python 根本没起来, 平台也能读到 reasoning.log,
# 而不是面对一个"什么都没有"的容器。用 touch 而非 : >> 重定向，避免 dash 下
# 重定向失败在命令执行前就报错、且不受 2>/dev/null 控制的边角行为。
if ! touch "$LOG" 2>/dev/null; then
    echo "reasoning error, code=0x80100000, message=output dir not writable: $OUTPUT_DIR" >&2
    exit 1
fi

# 解释器解析。基础镜像里是 python, 但换基础镜像就可能只剩 python3。
PY=""
for cand in python python3 /usr/bin/python3 /usr/local/bin/python3 /opt/conda/bin/python; do
    if command -v "$cand" >/dev/null 2>&1; then
        PY="$cand"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "reasoning error, code=0x80100000, message=no python interpreter found in PATH" >> "$LOG"
    exit 127
fi

if [ ! -f "$ENTRY" ]; then
    echo "reasoning error, code=0x80100000, message=inference entrypoint not found: $ENTRY" >> "$LOG"
    exit 127
fi

if ! cd "$APP_DIR"; then
    echo "reasoning error, code=0x80100000, message=cannot cd into $APP_DIR" >> "$LOG"
    exit 127
fi

set +e
"$PY" "$ENTRY" --input "$INPUT_DIR" --output "$OUTPUT_DIR"
rc=$?
set -e

if [ "$rc" -ne 0 ]; then
    # The platform parses /output/reasoning.log; make sure a fatal (non-Python)
    # failure still shows up there instead of silently ending the task.
    if ! grep -q "reasoning error" "$LOG" 2>/dev/null; then
        echo "reasoning error, code=0x80100000, message=platform_infer exited with code $rc (see container logs)" \
            >> "$LOG"
    fi
fi

exit "$rc"
