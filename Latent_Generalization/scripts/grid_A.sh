#!/bin/bash
# A) CIFAR 격자 32 (1x32x32, 3배 압축) — GPU1, 100k step
cd /home/ldh3122/SCLAB_2026FW/Generate_Model
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in diffusion flow; do
  N="cifar_${M}-lat1x32kl"
  echo "[학습] $N  $(date +%m-%d\ %H:%M:%S)"
  $PY -u train_baseline.py --dataset cifar --method $M --steps 100000 \
      --space latent --z-ch 1 --z-hw 32 --kl 1e-6 --ckpt-steps 33333 100000 \
      > logs/train_${N}.log 2>&1 \
    && echo "[완료] $N  $(date +%H:%M:%S)" || { echo "[실패] $N"; tail -3 logs/train_${N}.log; }
done
echo "=== A 완료 $(date +%m-%d\ %H:%M:%S) ==="
