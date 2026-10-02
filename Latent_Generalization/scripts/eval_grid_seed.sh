#!/bin/bash
# 학습이 끝난 run 을 순서대로 평가한다. $1 = 감시할 로그, $2 = 쓸 GPU
# 완료 판정은 로그의 "[완료] <run>" 마커로 한다 (pgrep 자기매칭 회피).
cd /home/ldh3122/SCLAB_2026FW/Latent_Generalization
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
LOG=$1
export CUDA_VISIBLE_DEVICES=$2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
shift 2
for RS in "$@"; do
  RUN=${RS%%:*}; ST=${RS##*:}
  CKPT=../Generate_Model/checkpoints/${RUN}_seed${SEED:-0}_s${ST}.pt
  while ! grep -q "^\[완료\] $RUN\b\|^\[실패\] $RUN\b" $LOG 2>/dev/null; do
    grep -qE "^=== [AB] 완료" $LOG 2>/dev/null && break
    sleep 60
  done
  if [ ! -f "$CKPT" ]; then echo "[건너뜀] $RUN — 체크포인트 없음 $(date +%H:%M:%S)"; continue; fi
  case $RUN in
    *_diffusion-*) OPT="--sampler ddpm" ;;
    *_flow-*)      OPT="--sampler euler_sde --churn 0.760" ;;
  esac
  echo "[평가] $RUN $OPT  $(date +%m-%d\ %H:%M:%S)"
  $PY -u evalcnn.py --ckpt "$CKPT" $OPT --n 10000 --nfe 100 > logs/eval_${RUN}.log 2>&1 \
    && echo "[평가완료] $RUN  $(date +%H:%M:%S)" \
    || { echo "[평가실패] $RUN"; tail -5 logs/eval_${RUN}.log; }
done
echo "=== 평가 전부 완료 ($LOG) $(date +%m-%d\ %H:%M:%S) ==="
