#!/usr/bin/env bash
# Fashion 픽셀 시간 재측정 — 반드시 단독 실행.
# 앞선 측정은 MNIST 를 다른 GPU 에서 동시 실행해 CPU/PCIe 경합이 생겼다
# (실측 오염: train_sec 편차 34%, seed0 생성시간이 다른 시드의 5배)
set -u
ROOT=/home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd $ROOT; mkdir -p logs
for SEED in 0 42 100; do
  OUT="experiment_results/fashion_speed_pixel_seed${SEED}.csv"
  [ -f "$OUT" ] && { echo "[SKIP] seed$SEED"; continue; }
  echo "[RUN ] fashion pixel seed$SEED  $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -u scripts/run_fashion_speed.py --which pixel --seed $SEED --max-steps 100000 \
    > "logs/retime_fashion_pixel_seed${SEED}.log" 2>&1
  echo "[DONE] fashion pixel seed$SEED  $(date +%H:%M:%S)"
done
echo "=== Fashion 픽셀 시간 재측정 완료 ==="
