#!/usr/bin/env bash
# 축소법 × 차원 스윕. 시간도 재므로 순차 실행.
set -u
ROOT=/home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd $ROOT; mkdir -p logs; GPU=${GPU:-1}
for DS in mnist fashion; do
  echo "[RUN ] $DS  $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MAX_STEPS=50000 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -u scripts/run_reducer_sweep.py --dataset $DS > "logs/reducer_${DS}.log" 2>&1
  echo "[DONE] $DS  $(date +%H:%M:%S)"
done
echo "=== 축소법 스윕 완료 ==="
