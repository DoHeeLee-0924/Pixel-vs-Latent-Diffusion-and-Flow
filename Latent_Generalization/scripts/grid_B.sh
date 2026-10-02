#!/bin/bash
# B) MNIST·Fashion 격자 16 vs 8 (256차원, 4배 압축) — GPU0, 30k step
cd /home/ldh3122/SCLAB_2026FW/Generate_Model
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for DS in mnist fashion; do
  for ZZ in 1:16 4:8; do
    ZC=${ZZ%%:*}; ZH=${ZZ##*:}
    for M in diffusion flow; do
      N="${DS}_${M}-lat${ZC}x${ZH}kl"
      echo "[학습] $N  $(date +%m-%d\ %H:%M:%S)"
      $PY -u train_baseline.py --dataset $DS --method $M --steps 30000 \
          --space latent --z-ch $ZC --z-hw $ZH --kl 1e-6 --ckpt-steps 10000 30000 \
          > logs/train_${N}.log 2>&1 \
        && echo "[완료] $N  $(date +%H:%M:%S)" || { echo "[실패] $N"; tail -3 logs/train_${N}.log; }
    done
  done
done
echo "=== B 완료 $(date +%m-%d\ %H:%M:%S) ==="
