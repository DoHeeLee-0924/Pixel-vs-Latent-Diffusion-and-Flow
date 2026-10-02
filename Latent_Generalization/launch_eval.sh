#!/usr/bin/env bash
# 체크포인트 전수를 CNN 기준(정확도·unknown)으로 재평가한다.
#
#   ./launch_eval.sh                 # 세 데이터셋 전부
#   ./launch_eval.sh mnist           # 하나만
#   N=2000 ./launch_eval.sh          # 표본 줄여 빠르게
#
# 학습은 하지 않는다. ../Generate_Model/checkpoints/ 를 읽어 평가만 다시 한다.
set -u
ROOT=/home/ldh3122/SCLAB_2026FW
HERE="$ROOT/Latent_Generalization"
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd "$HERE" || exit 1
mkdir -p results figures logs

GPU=${GPU:-0}
N=${N:-10000}
NFE=${NFE:-100}
DS=${1:-}
TS=$(date +%Y%m%d_%H%M%S)
LOG="logs/evalcnn_${DS:-all}_${TS}.log"

# 시간을 재는 실험이 아니라 평가라 GPU 공유는 치명적이지 않지만,
# sec_per_1000 열은 오염된다. 그 열로 속도를 주장하지 말 것.
CUDA_VISIBLE_DEVICES=$GPU MPLBACKEND=Agg OMP_NUM_THREADS=8 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  nohup "$PY" -u evalcnn.py --all --n "$N" --nfe "$NFE" \
    ${DS:+--dataset $DS} > "$LOG" 2>&1 &
PID=$!
disown
echo "$PID" > logs/evalcnn.pid
echo "[START] PID=$PID  GPU=$GPU  n=$N  NFE=$NFE  대상=${DS:-전체}"
echo "        LOG : $HERE/$LOG"
echo "        진행: tail -f $HERE/$LOG"
echo "        중단: kill \$(cat $HERE/logs/evalcnn.pid)"
