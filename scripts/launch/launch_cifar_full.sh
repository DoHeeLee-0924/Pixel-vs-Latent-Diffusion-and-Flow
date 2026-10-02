#!/usr/bin/env bash
# CIFAR 본 실험: 최적 잠재(12x12x8) vs 픽셀 baseline, 동일 100k step
#
# ⚠ 이 실행기의 결과는 폐기됐다 (PROJECT_MAP.md §2 "무효가 된 것 — 버그 두 개").
#   AE_HW=12 가 실제로는 16x16 잠재를 만들고, 샘플러도 고치기 전 것이라
#   100k step 을 태워도 10~13% 가 나온다. 재현 검증 목적이 아니면 돌리지 말 것.
#   살아있는 CIFAR 실험은 launch_cifar_div.sh / launch_cifar_lam.sh 다.
set -u; cd /home/ldh3122/SCLAB_2026FW
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"; mkdir -p logs
GPU=${GPU:-1}; STEPS=${STEPS:-100000}
run() { # which extra_env...
  local W=$1; shift
  local OUT="experiment_results/cifar_full_${W}_seed0.csv"
  # 2026-09-17: 기존 결과가 experiment_results/deprecated/ 로 옮겨졌다.
  # 거기까지 보지 않으면 가드가 풀려 100k step 을 다시 태운다.
  [ -f "$OUT" ] || [ -f "experiment_results/deprecated/cifar_full_${W}_seed0.csv" ] \
    && { echo "[SKIP] $W (결과 존재 — deprecated/ 포함)"; return; }
  echo "[RUN ] $W  $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$GPU AE_CH=8 AE_HW=12 AE_EPOCHS=40 BASE=128 ATTN=1 \
    EVAL_EVERY=10000 N_EVAL=100 OMP_NUM_THREADS=8 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OUT_CSV=$OUT \
    $PY -u scripts/run_cifar_speed.py --which $W --seed 0 --max-steps $STEPS \
    > "logs/cifar_full_${W}.log" 2>&1
  echo "[DONE] $W  $(date +%H:%M:%S)"
}
run latent
run pixel
echo "=== CIFAR 본 실험 완료 ==="
