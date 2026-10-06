#!/bin/bash
# TTA 재평가 — 09-17 체크포인트(checkpoints/tta)를 보고서 샘플러(ddpm / euler_sde 0.760)로 다시 잰다.
# 학습은 다시 하지 않는다. 결과는 results/tta_sde/ (예전 결정적 샘플러 결과 results/tta/ 는 그대로 둔다)
#   $1 = GPU,  그 뒤 = run 이름 목록.  run 앞에 '+' 를 붙이면 --full (scan 조기종료 안 함)
cd /home/ldh3122/SCLAB_2026FW/Latent_Generalization
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
G=$1; shift
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=8 MPLBACKEND=Agg
OUT=results/tta_sde; LOG=logs/tta_sde; mkdir -p $OUT $LOG
for R in "$@"; do
  F=""; case $R in +*) R=${R#+}; F="--full";; esac
  [ -f $LOG/$R.done ] && { echo "[SKIP] $R"; continue; }
  echo "[평가] $R $F  $(date '+%m-%d %H:%M:%S')"
  $PY -u eval_tta.py --protocol --out $OUT --run $R $F > $LOG/eval_$R.log 2>&1 \
    && { touch $LOG/$R.done; grep -hE "★|미도달" $LOG/eval_$R.log | sed 's/^/    /'; } \
    || { echo "[실패] $R"; tail -3 $LOG/eval_$R.log; }
done
echo "=== GPU$G 끝 $(date '+%m-%d %H:%M:%S') ===" | tee $LOG/gpu$G.finished
