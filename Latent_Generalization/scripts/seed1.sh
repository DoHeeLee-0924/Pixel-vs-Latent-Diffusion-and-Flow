#!/bin/bash
# seed 반복 — 학습 직후 **같은 스크립트 안에서** 평가한다.
# (평가를 다음 학습과 겹치면 생성 시간이 최대 2.2배 부풀려진다. 전에 수치 12개를 버렸다.)
# $1 = GPU,  그 뒤 = "데이터셋:방법:공간플래그:steps" 목록
cd /home/ldh3122/SCLAB_2026FW
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
G=$1; shift
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for SPEC in "$@"; do
  IFS=: read -r DS M FLAGS N <<< "$SPEC"
  case "$FLAGS" in
    pixel) SP=""; SUF="" ;;
    *)     ZC=${FLAGS%x*}; ZH=${FLAGS#*x}
           SP="--space latent --z-ch $ZC --z-hw $ZH --kl 1e-6"; SUF="-lat${ZC}x${ZH}kl" ;;
  esac
  R="${DS}_${M}${SUF}"
  echo "[학습] ${R} seed1 ${N}step  $(date +%m-%d\ %H:%M:%S)"
  cd Generate_Model
  $PY -u train_baseline.py --dataset $DS --method $M --steps $N --seed 1 \
      $SP --ckpt-steps $N > logs/train_${R}_seed1.log 2>&1 \
    || { echo "[실패] $R"; tail -3 logs/train_${R}_seed1.log; cd ..; continue; }
  echo "[완료] $R  $(date +%H:%M:%S)"
  cd ../Latent_Generalization
  case $M in diffusion) OPT="--sampler ddpm";; *) OPT="--sampler euler_sde --churn 0.760";; esac
  $PY -u evalcnn.py --ckpt ../Generate_Model/checkpoints/${R}_seed1_s${N}.pt \
      $OPT --n 10000 --nfe 100 > logs/eval_${R}_seed1.log 2>&1 \
    && echo "[평가] $R  $(grep -oP '정확도\s+\K[0-9.]+(?=%)' logs/eval_${R}_seed1.log | tail -1)%" \
    || echo "[평가실패] $R"
  cd ..
done
echo "=== seed1 완료 (GPU$G) $(date +%m-%d\ %H:%M:%S) ==="
