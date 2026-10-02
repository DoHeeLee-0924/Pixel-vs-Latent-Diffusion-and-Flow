#!/usr/bin/env bash
# 종합 비교: 픽셀/UMAP/PCA/AE 를 동일 조건으로. 시간도 재므로 순차 실행.
set -u
cd /home/ldh3122/SCLAB_2026FW; PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
mkdir -p logs; GPU=${GPU:-0}
# 단독 실행 확인 — 다른 학습이 돌면 시간 측정이 4~5배 왜곡된다 (2026-08-26 실측)
OTHER=$(pgrep -af "run_.*\.py" | grep -v forkserver | grep -v "run_final_comparison" | wc -l)
if [ "$OTHER" -gt 0 ]; then
  echo "[중단] 다른 학습 프로세스 $OTHER 개가 실행 중이다. 시간 측정이 오염되므로 시작하지 않는다:"
  pgrep -af "run_.*\.py" | grep -v forkserver | grep -v "run_final_comparison"
  exit 1
fi
for DS in mnist fashion; do
  echo "[RUN ] $DS  $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$GPU STEPS=50000 N_EVAL=200 OMP_NUM_THREADS=8 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -u scripts/run_final_comparison.py --dataset $DS > "logs/final_cmp_${DS}.log" 2>&1
  echo "[DONE] $DS  $(date +%H:%M:%S)"
done
echo "=== 종합 비교 완료 ==="
