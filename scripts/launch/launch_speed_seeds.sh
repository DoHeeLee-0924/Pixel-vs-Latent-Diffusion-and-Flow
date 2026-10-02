#!/usr/bin/env bash
# MNIST 속도 재측정 — seed 42,100 추가 (seed 0 은 기존 결과 재사용)
# 픽셀/잠재를 같은 GPU 에서 순차 실행해야 시간 측정이 공정하다 (경합 방지)
set -u
ROOT=/home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd $ROOT; mkdir -p logs
GPU=${GPU:-1}
for SEED in 42 100; do
  for CFG in "pixel 0" "latent 6"; do
    set -- $CFG; W=$1; LAM=$2
    TAG="${W}$([ "$LAM" != "0" ] && echo _cg$LAM)_seed${SEED}"
    if [ -f "experiment_results/baseline_vs_umap_${TAG}.csv" ]; then
      echo "[SKIP] $TAG 이미 있음"; continue
    fi
    echo "[RUN ] $TAG  $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      $PY -u scripts/run_baseline_vs_umap.py --which $W --center-lambda $LAM --seed $SEED \
      > "logs/speed_${TAG}.log" 2>&1
    echo "[DONE] $TAG  $(date +%H:%M:%S)"
  done
done
echo "=== MNIST 속도 재측정 완료 ==="
