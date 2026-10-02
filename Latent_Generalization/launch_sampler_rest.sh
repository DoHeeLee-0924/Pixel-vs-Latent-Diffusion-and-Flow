#!/usr/bin/env bash
# 남은 샘플러 재측정 — Diffusion DDPM 4개 + Flow euler_sde 14개 × churn 2종 = 32 run.
#
#   ./launch_sampler_rest.sh
#
# churn 두 값은 **튜닝 후보가 아니라 규약 후보**다 (match_check.py 참조).
#   0.613 = 확산 eta=1 의 궤적 총 주입량(평균)과 동일
#   0.760 = 대표 스텝(중앙값) 기준 동일
# 어느 쪽을 규약으로 쓸지 10,000장 기준으로 정하려고 둘 다 돌린다.
#
# GPU 2장에 나눠 넣는다. ★ sec_per_1000 은 이 배치에서 두 스트림이 CPU·디코더를
# 나눠 쓰므로 **속도 근거로 인용하지 않는다**. 정확도는 seed 고정이라 영향 없다.
set -u
HERE=/home/ldh3122/SCLAB_2026FW/Latent_Generalization
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
CK=/home/ldh3122/SCLAB_2026FW/Generate_Model/checkpoints
cd "$HERE" || exit 1

# 아직 DDPM 으로 안 잰 diffusion run
DIFF="cifar_diffusion-lat16x8kl_seed0_tm_s390000
cifar_diffusion-lat4x16kl_seed0_tm_s250000
fashion_diffusion-lat2x8_seed0_s30000
mnist_diffusion-lat2x8_seed0_s30000"

# flow 는 14개 전부 (euler → euler_sde)
FLOW="mnist_flow-pca2x8_seed0_s30000
mnist_flow-lat2x8_seed0_s30000
mnist_flow-lat2x8kl_seed0_s30000
mnist_flow_seed0_s30000
fashion_flow-pca2x8_seed0_s30000
fashion_flow-lat2x8_seed0_s30000
fashion_flow-lat2x8kl_seed0_s30000
fashion_flow_seed0_s30000
cifar_flow-pca4x8_seed0_s100000
cifar_flow-lat16x8kl_seed0_s100000
cifar_flow-lat16x8kl_seed0_tm_s330000
cifar_flow-lat4x16kl_seed0_s100000
cifar_flow-lat4x16kl_seed0_tm_s246000
cifar_flow_seed0_s100000"

run_list() {   # $1=로그 $2=gpu  나머지=추가 인자, stdin=run 이름 목록
  local log=$1 gpu=$2; shift 2
  while read -r t; do
    [ -n "$t" ] || continue
    echo "### $t  ($*)" >> "$log"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" evalcnn.py --ckpt "$CK/$t.pt" --n 10000 \
      "$@" >> "$log" 2>&1 || echo "[FAIL] $t" >> "$log"
  done
}

# 스트림 A (GPU0): diffusion DDPM 4 → flow churn=0.613 14
( : > logs/sampler_restA.log
  echo "$DIFF" | run_list logs/sampler_restA.log 0 --sampler ddpm
  echo "$FLOW" | run_list logs/sampler_restA.log 0 --sampler euler_sde --churn 0.613
  echo "=== A 완료 ===" >> logs/sampler_restA.log
  touch logs/sampler_restA.done ) &

# 스트림 B (GPU1): flow churn=0.760 14
( : > logs/sampler_restB.log
  echo "$FLOW" | run_list logs/sampler_restB.log 1 --sampler euler_sde --churn 0.760
  echo "=== B 완료 ===" >> logs/sampler_restB.log
  touch logs/sampler_restB.done ) &

wait
echo "=== 전체 완료 ==="
