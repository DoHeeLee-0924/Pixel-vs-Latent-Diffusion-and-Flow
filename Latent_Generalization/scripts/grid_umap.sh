#!/bin/bash
# UMAP 생성 — 원래 연구 방향의 빈 칸. 디코더는 real 쌍(캐시) → 결과는 하한이다.
# $1 = GPU, $2.. = 데이터셋
cd /home/ldh3122/SCLAB_2026FW/Generate_Model
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
G=$1; shift
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for DS in "$@"; do
  case $DS in cifar) N=100000;; *) N=30000;; esac
  for M in diffusion flow; do
    R="${DS}_${M}-umap32"
    echo "[학습] $R  $(date +%m-%d\ %H:%M:%S)"
    $PY -u train_baseline.py --dataset $DS --method $M --steps $N \
        --space umap --z-ch 32 --umap-pairs real --ckpt-steps $N \
        > logs/train_${R}.log 2>&1 \
      && echo "[완료] $R  $(date +%H:%M:%S)" || { echo "[실패] $R"; tail -3 logs/train_${R}.log; }
  done
done
echo "=== U 완료 $(date +%m-%d\ %H:%M:%S) ==="
