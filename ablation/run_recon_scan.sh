#!/bin/bash
# recon/proto 配比重扫。
#   rw=0.0 已等于消融里的 w/o LRNP,rw=0.7 已等于 Full —— 这里只补 0.3 / 0.5 / 1.0 三个新点。
# 结构:29 个常规类按轮转切 8 组 × 3 个配比 = 24 个进程;ceramic_wafer(大图)单独 3 个进程。
# 特征 / 原型 / LRNP-A 权重全部命中消融阶段的缓存,不重算。
cd "$(dirname "$0")" || exit 1
PY=${PY:-python}
D=${DATA:-/path/to/dataset_root}
mkdir -p logs scan results

# 常规类清单(排除 ceramic_wafer,它单独处理)
$PY run_ablation.py --dataset "$D" --list-classes 2>/dev/null \
  | sed -n 's/^ *//p' | grep -v '可评测类别' | grep -v '^$' | grep -v '^ceramic_wafer$' > scan/others.txt
echo "[scan] 常规类 $(wc -l < scan/others.txt) 个 + ceramic_wafer"

# group <组号1-8>  -> 该类组的空格分隔清单
group() { awk -v g="$1" -v n=8 'NR % n == (g % n)' scan/others.txt | tr '\n' ' '; }

# launch <rw> <pw> <标签后缀> <组号> <GPU号>
launch() {
  local rw=$1 pw=$2 suf=$3 grp=$4 gpu=$5
  CUDA_VISIBLE_DEVICES=$gpu PYTHONIOENCODING=utf-8 \
    $PY run_ablation.py --dataset "$D" --device cuda \
      --classes $(group "$grp") \
      --label "rw${rw}" --set recon_weight="$rw" proto_weight="$pw" \
      --tag "scan${suf}_g${grp}" > "logs/scan${suf}_g${grp}.log" 2>&1 &
}

for rw_pair in "0.3 0.7 03" "0.5 0.5 05" "1.0 0.0 10"; do
  set -- $rw_pair
  for grp in 1 2 3 4 5 6 7 8; do
    launch "$1" "$2" "$3" "$grp" "$(( (grp - 1) % 8 ))"
    sleep 0.5
  done
done

# ceramic_wafer:三个配比各占一张卡(单配置约 11 分钟)
for spec in "0.3 0.7 03 0" "0.5 0.5 05 3" "1.0 0.0 10 6"; do
  set -- $spec
  CUDA_VISIBLE_DEVICES=$4 PYTHONIOENCODING=utf-8 \
    $PY run_ablation.py --dataset "$D" --device cuda \
      --classes ceramic_wafer --label "rw$1" \
      --set recon_weight="$1" proto_weight="$2" \
      --tag "scan${3}_cw" > "logs/scan${3}_cw.log" 2>&1 &
done

echo "[scan] 已启动 $(jobs -pr | wc -l) 个进程,等待完成..."
wait
echo "[scan] 全部结束。scan 结果文件数: $(ls -1 results/ablation_results_scan*.json 2>/dev/null | wc -l)"
