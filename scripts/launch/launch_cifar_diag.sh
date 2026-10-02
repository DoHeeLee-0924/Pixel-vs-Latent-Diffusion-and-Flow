#!/usr/bin/env bash
# CIFAR 픽셀 baseline 진단: 12k step 에서 모델/샘플러/가이던스를 분리해 잰다.
set -u; cd /home/ldh3122/SCLAB_2026FW
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"; mkdir -p logs
GPU=${GPU:-1}; STEPS=${STEPS:-12000}
for W in pixel latent; do
  echo "[RUN ] $W $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$GPU AE_CH=8 AE_HW=12 AE_EPOCHS=40 BASE=128 ATTN=1 \
    OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -u scripts/run_cifar_diag.py --which $W --steps $STEPS --eval-n 50 \
    > "logs/cifar_diag_${W}_${STEPS}.log" 2>&1
  echo "[DONE] $W $(date +%H:%M:%S)"
done
echo "=== 진단 완료 ==="
