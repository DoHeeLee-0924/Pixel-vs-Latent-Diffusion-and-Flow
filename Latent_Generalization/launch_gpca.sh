#!/usr/bin/env bash
# 전역 PCA 생성 — CIFAR 3배 (k=1024) × {확산, 흐름}.
#
# 예측은 **돌리기 전에** PREREGISTER_20260923_gpca.md 에 적었다. 결과를 보고
# 그 문서를 고치지 않는다.
#
# 용량: MLP width 1024 · depth 7 = 39.19M. 상대 AE 4x16x16 은 38.65M(UNet).
#   gm/mlp.py 의 기본값(1152·6)은 in_ch=32 기준이라 k=1024 에서 41.67M 로 뜬다.
set -u
HERE=/home/ldh3122/SCLAB_2026FW
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd "$HERE/Generate_Model" || exit 1
LOG="$HERE/Latent_Generalization/logs"

common="--dataset cifar --space gpca --z-ch 1024 --steps 100000 \
        --mlp-width 1024 --mlp-depth 7 --seed 0"

( CUDA_VISIBLE_DEVICES=0 $PY train_baseline.py $common --method diffusion \
    > "$LOG/gpca_diffusion.log" 2>&1
  touch "$LOG/gpca_diffusion.done" ) &

( CUDA_VISIBLE_DEVICES=1 $PY train_baseline.py $common --method flow \
    > "$LOG/gpca_flow.log" 2>&1
  touch "$LOG/gpca_flow.done" ) &

wait
echo "=== 학습 완료 ==="
