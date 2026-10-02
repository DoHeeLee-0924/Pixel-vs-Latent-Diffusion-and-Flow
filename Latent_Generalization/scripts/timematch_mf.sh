#!/bin/bash
# 같은 시간 예산: MNIST·Fashion 잠재를 픽셀과 같은 벽시계 시간까지 학습한다.
# 픽셀 30k = 1.40h, 잠재 30k = 0.40h  →  같은 시간이면 잠재는 약 105k step.
# seed1 반복이 끝나기를 기다렸다가 GPU0 에서 이어 돌린다.
cd /home/ldh3122/SCLAB_2026FW/Latent_Generalization
while ! grep -q "^=== S 완료" logs/grid_S.log 2>/dev/null; do sleep 60; done
cd /home/ldh3122/SCLAB_2026FW/Generate_Model
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for DS in mnist fashion; do
  for M in diffusion flow; do
    N="${DS}_${M}-lat2x8kl"
    echo "[학습] ${N} 105k(시간맞춤)  $(date +%m-%d\ %H:%M:%S)"
    $PY -u train_baseline.py --dataset $DS --method $M --steps 105000 \
        --space latent --z-ch 2 --z-hw 8 --kl 1e-6 --ckpt-steps 105000 \
        > logs/train_${N}_tm.log 2>&1 \
      && echo "[완료] $N  $(date +%H:%M:%S)" || { echo "[실패] $N"; tail -3 logs/train_${N}_tm.log; }
  done
done
echo "=== T 완료 $(date +%m-%d\ %H:%M:%S) ==="
