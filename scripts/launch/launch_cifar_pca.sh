#!/usr/bin/env bash
# 천장이 살아남은 축소법으로 확산까지. PCA-1024(88.0%) vs AE-공간 16x16x4(88.5%)
# — 천장과 차원을 맞춘 비교다. 단 PCA 는 평평해서 MLP, AE-공간은 UNet 이라 구조가 다르다.
set -u; cd /home/ldh3122/SCLAB_2026FW
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"; mkdir -p logs
GPU=${GPU:-1}
run(){ local NAME=$1; shift
  echo "[RUN ] $NAME $(date +%H:%M:%S)"
  env CUDA_VISIBLE_DEVICES=$GPU BASE=128 ATTN=1 OMP_NUM_THREADS=8 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY -u scripts/run_cifar_curve.py "$@" --div-marks 20000,40000 --div-n 200 \
      > "logs/red_${NAME}.log" 2>&1
  echo "[DONE] $NAME $(date +%H:%M:%S)"
}
run pca1024      --which pca --k 1024
run lat16x16x4   --which latent --ae-ch 4 --ae-hw 12 --nd 2
echo "=== 축소법 확산 완료 $(date +%H:%M:%S) ==="
