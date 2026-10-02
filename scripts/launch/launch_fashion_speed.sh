#!/usr/bin/env bash
# Fashion 속도 실험 — 시간 측정이 목적이라 순차 실행 (GPU 경합 방지)
set -u
ROOT=/home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd $ROOT; mkdir -p logs; GPU=${GPU:-0}
for SEED in 0 42 100; do
  for CFG in "latent 6" "pixel 0"; do
    set -- $CFG; W=$1; LAM=$2
    TAG="${W}$([ "$LAM" != "0" ] && echo _cg$LAM)_seed${SEED}"
    [ -f "experiment_results/fashion_speed_${TAG}.csv" ] && { echo "[SKIP] $TAG"; continue; }
    echo "[RUN ] $TAG  $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY -u scripts/run_fashion_speed.py --which $W --center-lambda $LAM --seed $SEED \
      > "logs/fspeed_${TAG}.log" 2>&1
    echo "[DONE] $TAG  $(date +%H:%M:%S)"
  done
done
echo "=== Fashion 속도 실험 완료 ==="
