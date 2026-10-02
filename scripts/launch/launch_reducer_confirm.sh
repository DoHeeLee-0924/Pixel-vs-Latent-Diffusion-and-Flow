#!/usr/bin/env bash
# 확정 실험: AE k=32, λ=0/6, seed 3개, 100k step (픽셀과 동일)
set -u
ROOT=/home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd $ROOT; mkdir -p logs; GPU=${GPU:-1}
for DS in mnist fashion; do
  for SEED in 0 42 100; do
    F="experiment_results/reducer_sweep_${DS}_seed${SEED}.csv"
    [ -f "$F" ] && { echo "[SKIP] $DS seed$SEED"; continue; }
    echo "[RUN ] $DS seed$SEED  $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MAX_STEPS=100000 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY -u scripts/run_reducer_sweep.py --dataset $DS --seed $SEED --only "ae:32" \
      > "logs/confirm_${DS}_seed${SEED}.log" 2>&1
    echo "[DONE] $DS seed$SEED  $(date +%H:%M:%S)"
  done
done
echo "=== 확정 실험 완료 ==="
