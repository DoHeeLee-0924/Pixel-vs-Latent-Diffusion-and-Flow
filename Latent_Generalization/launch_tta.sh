#!/usr/bin/env bash
# Time-to-accuracy 실험 — 설계는 eval_tta.py 머리말.
#
#   ./launch_tta.sh pixel-train  <ds> <method>      픽셀 학습 (상한 = 기존 학습시간)
#   ./launch_tta.sh pixel-eval   <ds>               픽셀 두 방법 평가 → 기준시간 파일
#   ./launch_tta.sh latent       <ds> [method...]   잠재 학습(기준시간까지) + 평가
#
# GPU 는 CUDA_VISIBLE_DEVICES 로 고른다. 이미 끝난 단계는 마커(logs/tta/*.trained|.evaluated)로 건너뛴다.
set -u
LG=/home/ldh3122/SCLAB_2026FW/Latent_Generalization
GM=/home/ldh3122/SCLAB_2026FW/Generate_Model
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
CK=$GM/checkpoints/tta
LOG=$LG/logs/tta
RES=$LG/results/tta
mkdir -p "$CK" "$LOG" "$RES"
export MPLBACKEND=Agg OMP_NUM_THREADS=8

# 데이터셋별 고정값
#   INT   체크포인트 간격(분)
#   PMAX  픽셀 상한(분) ≈ 기존 baseline 학습시간 (MNIST·Fashion 30k step 1.40h=84분,
#         CIFAR 100k step 4.72h=283분 → 간격 배수로 290분)
#   WU    LR warmup = 기존 run 과 같게 (min(5000, steps//20))
declare -A INT=([mnist]=2 [fashion]=2 [cifar]=10)
declare -A PMAX=([mnist]=84 [fashion]=84 [cifar]=290)
declare -A WU=([mnist]=1500 [fashion]=1500 [cifar]=5000)
# 잠재 공간: "space z_ch z_hw kl"  — Latent_Generalization 표에 이미 있는 것과 같은 설정
declare -A LATENTS=(
  [mnist]="latent:2:8:1e-6 pca:2:8:0"
  [fashion]="latent:2:8:1e-6 pca:2:8:0"
  [cifar]="latent:4:16:1e-6 latent:16:8:1e-6 pca:4:8:0"
)

run_name() {  # ds method space zc zh kl
  local s="$1_$2"
  case "$3" in
    latent) s+="-lat$4x$5"; [ "$6" != "0" ] && s+="kl" ;;
    pca)    s+="-pca$4x$5" ;;
  esac
  echo "${s}_seed0_tta"
}

train() {  # ds method space zc zh kl max_min
  local D=$1 M=$2 SP=$3 ZC=$4 ZH=$5 KL=$6 MAX=$7
  local RUN; RUN=$(run_name "$D" "$M" "$SP" "$ZC" "$ZH" "$KL")
  if [ -f "$LOG/$RUN.trained" ]; then echo "[SKIP 학습] $RUN"; return 0; fi
  rm -f "$CK/${RUN}"_m*.pt                       # 끊긴 이전 시도와 섞이지 않게
  local extra=()
  [ "$SP" != "pixel" ] && extra+=(--z-ch "$ZC" --z-hw "$ZH")
  [ "$KL" != "0" ] && extra+=(--kl "$KL")
  echo "[학습] $RUN  상한 ${MAX}분 · ${INT[$D]}분 간격  GPU=${CUDA_VISIBLE_DEVICES:-?}  $(date '+%m-%d %H:%M:%S')"
  ( cd "$GM" && $PY -u train_baseline.py --dataset "$D" --method "$M" --space "$SP" "${extra[@]}" \
      --steps 1000000000 --max-minutes "$MAX" --ckpt-every-min "${INT[$D]}" \
      --warmup "${WU[$D]}" --ckpt-dir "$CK" --tag tta --log-every 1000 ) \
      > "$LOG/train_$RUN.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && grep -q "학습 완료" "$LOG/train_$RUN.log"; then
    touch "$LOG/$RUN.trained"
    grep -hE "시작비용|시간 상한|학습 완료" "$LOG/train_$RUN.log" | sed 's/^/    /'
  else
    echo "[실패] $RUN (rc=$rc) — $LOG/train_$RUN.log"; tail -5 "$LOG/train_$RUN.log"; return 1
  fi
}

evaluate() {  # run [--full]
  local RUN=$1; shift
  if [ -f "$LOG/$RUN.evaluated" ]; then echo "[SKIP 평가] $RUN"; return 0; fi
  echo "[평가] $RUN $*  $(date '+%m-%d %H:%M:%S')"
  ( cd "$LG" && $PY -u eval_tta.py --run "$RUN" "$@" ) > "$LOG/eval_$RUN.log" 2>&1
  if [ $? -eq 0 ]; then
    touch "$LOG/$RUN.evaluated"
    grep -hE "복원천장|★|미도달|n=10000" "$LOG/eval_$RUN.log" | sed 's/^/    /'
  else
    echo "[실패] 평가 $RUN — $LOG/eval_$RUN.log"; tail -5 "$LOG/eval_$RUN.log"; return 1
  fi
}

cmd=${1:-}; shift || true
case "$cmd" in
  pixel-train)
    D=$1; M=$2
    train "$D" "$M" pixel 0 0 0 "${PMAX[$D]}"
    ;;
  pixel-eval)
    D=$1
    for M in diffusion flow; do
      R=$(run_name "$D" "$M" pixel 0 0 0)
      [ -f "$LOG/$R.trained" ] || { echo "[오류] $R 학습이 안 끝났다"; exit 1; }
      evaluate "$R" || exit 1
    done
    ( cd "$LG" && $PY eval_tta.py --tref "$D" ) > "$RES/tref_$D.txt" 2> "$LOG/tref_$D.log" \
      || { rm -f "$RES/tref_$D.txt"; cat "$LOG/tref_$D.log"; exit 1; }
    echo "[기준시간] $D = $(cat "$RES/tref_$D.txt")분  ($(tail -1 "$LOG/tref_$D.log"))"
    ;;
  latent)
    D=$1; shift
    METHODS=${*:-diffusion flow}
    [ -f "$RES/tref_$D.txt" ] || { echo "[오류] $D 기준시간 없음 — pixel-eval 먼저"; exit 1; }
    TREF=$(cat "$RES/tref_$D.txt")
    # 체크포인트 실제 시각은 눈금을 몇 초 넘긴다 (16.003분). 눈금 기준으로 올림해야
    # 한 간격을 더 주지 않는다
    MAX=$(python3 -c "import math; i=${INT[$D]}; print(max(i, math.ceil(($TREF - 0.5)/i)*i))")
    echo "[잠재] $D  기준시간 ${TREF}분 → 상한 ${MAX}분  방법: $METHODS"
    for spec in ${LATENTS[$D]}; do
      IFS=: read -r SP ZC ZH KL <<< "$spec"
      for M in $METHODS; do
        train "$D" "$M" "$SP" "$ZC" "$ZH" "$KL" "$MAX" || continue
        evaluate "$(run_name "$D" "$M" "$SP" "$ZC" "$ZH" "$KL")" --full
      done
    done
    ;;
  *)
    sed -n '2,9p' "$0"; exit 1 ;;
esac
