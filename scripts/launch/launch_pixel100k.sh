#!/usr/bin/env bash
# 픽셀을 100,000 step 으로 연장 — 잠재와 step 수를 맞춘다.
# Fashion 픽셀이 45k 에서 미수렴(seed42 71.6→78.3 상승 중)이라 격차가 과소평가된다.
set -u
ROOT=/home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd $ROOT; mkdir -p logs; GPU=${GPU:-0}; WHICH=${WHICH:-both}
run_one () { # dataset seed
  local DS=$1 SEED=$2
  if [ "$DS" = "mnist" ]; then
    SFX=$([ "$SEED" = "0" ] && echo "" || echo "_seed${SEED}")
    OUT="experiment_results/baseline_vs_umap_pixel${SFX}.csv"
    CMD="scripts/run_baseline_vs_umap.py --which pixel --seed $SEED --max-steps 100000"
  else
    OUT="experiment_results/fashion_speed_pixel_seed${SEED}.csv"
    CMD="scripts/run_fashion_speed.py --which pixel --seed $SEED --max-steps 100000"
  fi
  if [ -f "$OUT" ] && [ "$(python3 -c "import pandas as pd;print(pd.read_csv('$OUT',encoding='utf-8-sig').step.max())")" = "100000" ]; then
    echo "[SKIP] $DS pixel seed$SEED (이미 100k)"; return
  fi
  echo "[RUN ] $DS pixel seed$SEED  $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -u $CMD > "logs/px100k_${DS}_seed${SEED}.log" 2>&1
  echo "[DONE] $DS pixel seed$SEED  $(date +%H:%M:%S)"
}
for SEED in 0 42 100; do
  [ "$WHICH" = "mnist" ] || [ "$WHICH" = "both" ] && run_one mnist $SEED
done
for SEED in 0 42 100; do
  [ "$WHICH" = "fashion" ] || [ "$WHICH" = "both" ] && run_one fashion $SEED
done
echo "=== 픽셀 100k 연장 완료 ==="
