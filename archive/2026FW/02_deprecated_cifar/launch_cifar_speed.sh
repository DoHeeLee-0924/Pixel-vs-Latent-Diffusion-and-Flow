#!/usr/bin/env bash
# CIFAR 시간-정확도: 픽셀 vs AE 잠재, seed 3개.
# 시간 측정이 목적이므로 **순차 실행** (동시 실행하면 GPU 경합으로 시간이 오염된다)
set -u
ROOT=/home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd $ROOT; mkdir -p logs
GPU=${GPU:-0}; STEPS=${STEPS:-30000}
for SEED in 0 42 100; do
  for W in latent pixel; do
    F="experiment_results/cifar_speed_${W}_seed${SEED}.csv"
    [ -f "$F" ] && { echo "[SKIP] $W seed$SEED"; continue; }
    echo "[RUN ] $W seed$SEED  $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      $PY -u run_cifar_speed.py --which $W --seed $SEED --max-steps $STEPS \
      > "logs/cifar_speed_${W}_seed${SEED}.log" 2>&1
    echo "[DONE] $W seed$SEED  $(date +%H:%M:%S)"
  done
done
echo "=== CIFAR 속도 실험 완료 ==="
