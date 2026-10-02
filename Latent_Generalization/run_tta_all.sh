#!/usr/bin/env bash
# Time-to-accuracy 전체 대기열 — GPU 두 장.
#
#   GPU1: 픽셀 MNIST(D,F) → 평가 → 픽셀 Fashion(D,F) → 평가 → 픽셀 CIFAR Diffusion
#         → (CIFAR Flow 학습 끝 대기) → 픽셀 CIFAR 평가 → 잠재 CIFAR Flow
#   GPU0: (PCA 재학습 끝 대기) → 잠재 MNIST → 잠재 Fashion → 픽셀 CIFAR Flow
#         → (CIFAR 기준시간 대기) → 잠재 CIFAR Diffusion
#
# 두 GPU 는 같은 A6000 이고, 데이터가 GPU 상주라 서로의 학습시간을 거의 오염시키지 않는다.
# 기다림은 프로세스 이름이 아니라 PID(kill -0)와 마커 파일로 한다 (pgrep 자기매칭 함정).
#
#   nohup ./run_tta_all.sh gpu1 > logs/tta/queue_gpu1.log 2>&1 &
#   nohup ./run_tta_all.sh gpu0 <기다릴 PID...> > logs/tta/queue_gpu0.log 2>&1 &
set -u
LG=/home/ldh3122/SCLAB_2026FW/Latent_Generalization
L=$LG/launch_tta.sh
RES=$LG/results/tta
LOG=$LG/logs/tta
mkdir -p "$LOG" "$RES"

wait_file() { while [ ! -f "$1" ]; do sleep 60; done; }

case "${1:-}" in
  gpu1)
    export CUDA_VISIBLE_DEVICES=1
    for D in mnist fashion; do
      $L pixel-train "$D" diffusion
      $L pixel-train "$D" flow
      $L pixel-eval "$D"
    done
    $L pixel-train cifar diffusion
    echo "[대기] cifar_flow 픽셀 학습(GPU0) $(date '+%m-%d %H:%M')"
    wait_file "$LOG/cifar_flow_seed0_tta.trained"
    $L pixel-eval cifar
    $L latent cifar flow
    echo "=== GPU1 대기열 끝 $(date '+%m-%d %H:%M') ==="
    ;;
  gpu0)
    shift
    export CUDA_VISIBLE_DEVICES=0
    for P in "$@"; do
      echo "[대기] PID $P 종료 $(date '+%m-%d %H:%M')"
      while kill -0 "$P" 2>/dev/null; do sleep 60; done
    done
    for D in mnist fashion; do
      echo "[대기] $D 기준시간 $(date '+%m-%d %H:%M')"
      wait_file "$RES/tref_$D.txt"
      $L latent "$D"
    done
    $L pixel-train cifar flow
    echo "[대기] cifar 기준시간 $(date '+%m-%d %H:%M')"
    wait_file "$RES/tref_cifar.txt"
    $L latent cifar diffusion
    echo "=== GPU0 대기열 끝 $(date '+%m-%d %H:%M') ==="
    ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
