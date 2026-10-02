#!/usr/bin/env bash
# RF-EMA 수정 후 재측정. 시간 측정이 목적이라 순차 실행.
set -u
ROOT=/home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd $ROOT; mkdir -p logs; GPU=${GPU:-1}
echo "--- MNIST 잠재 재측정 (시드 3) ---"
for SEED in 0 42 100; do
  SFX=$([ "$SEED" = "0" ] && echo "" || echo "_seed${SEED}")
  [ -f "experiment_results/baseline_vs_umap_latent_cg6${SFX}.csv" ] && { echo "[SKIP] seed$SEED"; continue; }
  echo "[RUN ] mnist latent seed$SEED $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -u scripts/run_baseline_vs_umap.py --which latent --center-lambda 6 --seed $SEED \
    > "logs/rfema_mnist_latent_seed${SEED}.log" 2>&1
  echo "[DONE] mnist latent seed$SEED $(date +%H:%M:%S)"
done
echo "--- Fashion 전체 (시드 3) ---"
for SEED in 0 42 100; do
  for CFG in "latent 6" "pixel 0"; do
    set -- $CFG; W=$1; LAM=$2
    TAG="${W}$([ "$LAM" != "0" ] && echo _cg$LAM)_seed${SEED}"
    [ -f "experiment_results/fashion_speed_${TAG}.csv" ] && { echo "[SKIP] $TAG"; continue; }
    echo "[RUN ] fashion $TAG $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY -u scripts/run_fashion_speed.py --which $W --center-lambda $LAM --seed $SEED \
      > "logs/rfema_fashion_${TAG}.log" 2>&1
    echo "[DONE] fashion $TAG $(date +%H:%M:%S)"
  done
done
echo "=== RF-EMA 재측정 완료 ==="
