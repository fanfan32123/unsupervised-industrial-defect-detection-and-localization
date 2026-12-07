#!/bin/bash
# 并行消融:把 30 个类别按轮转切到多张卡上,每个进程一类一卡,最后合并出总表。
#
# 用法:
#   bash run_parallel.sh            # 默认用全部可见 GPU
#   bash run_parallel.sh 4          # 只用前 4 张卡
#   EPOCHS=18 bash run_parallel.sh  # 覆盖训练轮数
#
# 产物:
#   logs/part<i>.log        每个分片的完整终端输出
#   results/ablation_results_part<i>.json
#   results/ablation_results_merged.json + ablation_macro_merged.csv
set -e
cd "$(dirname "$0")"

PY=${PY:-python}
DATA=${DATA:-/path/to/dataset_root}
EPOCHS=${EPOCHS:-18}
BATCH=${BATCH:-16}
NGPU=${1:-0}

mkdir -p logs results cache

if [ "$NGPU" -le 0 ]; then
  NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
fi
echo "[run_parallel] 使用 $NGPU 张卡, 数据集 $DATA, epochs=$EPOCHS"

# 1) 先抽一份类别清单(不占卡)
$PY run_ablation.py --dataset "$DATA" --list-classes > results/_classes_raw.txt 2>&1
sed -n 's/^ *//p' results/_classes_raw.txt | grep -v '下可评测类别' | grep -v '^$' > results/classes.txt
N=$(wc -l < results/classes.txt)
echo "[run_parallel] 可评测类别 $N 个"
head -3 results/classes.txt

# 2) 轮转分片并并行启动
pids=()
for ((g = 0; g < NGPU; g++)); do
  awk -v g=$g -v n=$NGPU 'NR % n == g' results/classes.txt > results/shard_$g.txt
  CLASSES=$(tr '\n' ' ' < results/shard_$g.txt)
  [ -z "${CLASSES// /}" ] && continue
  echo "[run_parallel] GPU $g <- $(wc -l < results/shard_$g.txt) 类"
  CUDA_VISIBLE_DEVICES=$g PYTHONIOENCODING=utf-8 \
    $PY run_ablation.py --dataset "$DATA" --device cuda --epochs "$EPOCHS" --batch-size "$BATCH" \
      --classes $CLASSES --tag part$g > logs/part$g.log 2>&1 &
  pids+=($!)
done

# 3) 等全部完成
fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=$((fail + 1))
done
echo "[run_parallel] 分片结束, 失败分片数=$fail"

# 4) 合并出最终两张表
$PY merge_ablation.py --out ./results
echo "[run_parallel] 完成。逐类明细见 results/ablation_results_merged.json,日志见 logs/"
