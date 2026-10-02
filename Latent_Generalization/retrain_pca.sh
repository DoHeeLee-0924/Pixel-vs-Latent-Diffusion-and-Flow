#!/usr/bin/env bash
# PCA 체크포인트 재학습 — report_pca.ipynb 를 채우기 위한 것.
#
# 왜 필요한가: PCA run 의 확산 체크포인트가 세 데이터셋 모두 지워져 있다
# (eval CSV 만 남아 있다). PCA 는 워크숍 로드맵의 03 단계 통제군이라 빼면 안 된다.
#
# 설정은 Generate_Model/launch_latent.sh 의 PCA 분기와 **글자 그대로 같다**.
#   mnist/fashion  z=2:8  (8배 압축)   30k step
#   cifar          z=4:8  (12배 압축) 100k step
# 다른 값을 쓰면 이미 있는 AE/pixel 결과와 비교가 깨진다.
#
#   ./retrain_pca.sh                 # 바로 시작
#   WAIT_PID=12345 ./retrain_pca.sh  # 그 PID 가 끝난 뒤 시작 (GPU 경합 회피)
set -u
GM=/home/ldh3122/SCLAB_2026FW/Generate_Model
LG=/home/ldh3122/SCLAB_2026FW/Latent_Generalization
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
cd "$GM" || exit 1
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 앞 작업이 끝날 때까지 기다린다. pgrep 으로 이름을 잡으면 자기 자신을 잡아
# 영원히 기다리므로(과거 사고), **PID 로만** 기다린다.
W=${WAIT_PID:-}
if [ -n "$W" ]; then
  echo "[대기] PID $W 종료를 기다린다 $(date +%H:%M:%S)"
  while kill -0 "$W" 2>/dev/null; do sleep 30; done
  echo "[대기] 끝 $(date +%H:%M:%S)"
fi

declare -A Z=([mnist]=2:8 [fashion]=2:8 [cifar]=4:8)
declare -A ST=([mnist]=30000 [fashion]=30000 [cifar]=100000)

for D in mnist fashion cifar; do
  ZC=${Z[$D]%%:*}; ZH=${Z[$D]##*:}; S=${ST[$D]}
  for M in diffusion flow; do
    NAME="${D}_${M}-pca${ZC}x${ZH}"
    CK="checkpoints/${NAME}_seed0_s${S}.pt"
    if [ -f "$CK" ]; then echo "[SKIP] $NAME — 이미 있음"; continue; fi
    echo "[학습] $NAME  steps=$S  $(date +%H:%M:%S)"
    $PY -u train_baseline.py --dataset "$D" --method "$M" --steps "$S" \
        --space pca --z-ch "$ZC" --z-hw "$ZH" --ckpt-steps $((S/3)) "$S" \
        > "logs/train_${NAME}.log" 2>&1 \
      && echo "[완료] $NAME  $(date +%H:%M:%S)" \
      || { echo "[실패] $NAME"; tail -5 "logs/train_${NAME}.log"; }
  done
done

echo "=== 학습 끝. CNN 평가로 넘어간다 $(date +%H:%M:%S) ==="
cd "$LG" || exit 1
MPLBACKEND=Agg $PY -u evalcnn.py --all --n 10000 --nfe 100
echo "=== PCA 재학습 + 평가 완료 $(date '+%m-%d %H:%M:%S') ==="
