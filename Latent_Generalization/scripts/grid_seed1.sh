#!/bin/bash
# 잡음 하한선 측정: Fashion 격자 실험을 seed 1 로 반복한다 — GPU0
cd /home/ldh3122/SCLAB_2026FW/Generate_Model
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for ZZ in 1:16 4:8; do
  ZC=${ZZ%%:*}; ZH=${ZZ##*:}
  for M in diffusion flow; do
    N="fashion_${M}-lat${ZC}x${ZH}kl"
    echo "[학습] ${N} seed1  $(date +%m-%d\ %H:%M:%S)"
    $PY -u train_baseline.py --dataset fashion --method $M --steps 30000 --seed 1 \
        --space latent --z-ch $ZC --z-hw $ZH --kl 1e-6 --ckpt-steps 30000 \
        > logs/train_${N}_seed1.log 2>&1 \
      && echo "[완료] $N  $(date +%H:%M:%S)" || { echo "[실패] $N"; tail -3 logs/train_${N}_seed1.log; }
  done
done
echo "=== S 완료 $(date +%m-%d\ %H:%M:%S) ==="
