#!/usr/bin/env bash
# ============================================================
# truncation 대안 실험 2종 백그라운드 실행기
#
#   실험 2 (GPU 1, ~20분) : scripts/run_sampling_guidance.py
#       샘플링 시점 소프트 가이던스 vs 사후 truncation. 재학습 없음.
#   실험 1 (GPU 0, ~10시간): scripts/run_core_training.py
#       코어 데이터 학습 + random-n 대조군. 54조건 × 100k step.
#
#   ./launch_truncation_alternatives.sh          # 둘 다
#   ./launch_truncation_alternatives.sh guid     # 실험 2 만
#   ./launch_truncation_alternatives.sh core     # 실험 1 만
#
# 중단 후 재실행하면 CSV/체크포인트를 보고 끝난 조건은 건너뛰고 이어간다.
# ============================================================
set -u

ROOT="/home/ldh3122/SCLAB_2026FW"
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd "$ROOT" || exit 1
mkdir -p logs

WHICH="${1:-both}"
TS=$(date +%Y%m%d_%H%M%S)

COMMON_ENV=(MPLBACKEND=Agg OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
            OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 NUMBA_NUM_THREADS=8)

start() {   # start <name> <gpu> <pidfile> <script> [args...]
    local name=$1 gpu=$2 pidf=$3; shift 3
    if [ -f "logs/$pidf" ] && kill -0 "$(cat "logs/$pidf")" 2>/dev/null; then
        echo "[SKIP] $name 이 이미 실행 중입니다 (PID $(cat "logs/$pidf"))."
        return
    fi
    local log="logs/${name}_${TS}.log"
    CUDA_VISIBLE_DEVICES="$gpu" env "${COMMON_ENV[@]}" \
        nohup "$PY" -u "$@" > "$log" 2>&1 &
    local pid=$!
    disown
    echo "$pid" > "logs/$pidf"
    echo "[START] $name  GPU=$gpu  PID=$pid"
    echo "        LOG : $ROOT/$log"
    echo "        진행: tail -f $ROOT/$log"
}

if [ "$WHICH" = "both" ] || [ "$WHICH" = "guid" ]; then
    start sampling_guidance 1 sampling_guidance.pid scripts/run_sampling_guidance.py
fi
if [ "$WHICH" = "both" ] || [ "$WHICH" = "core" ]; then
    start core_training 0 core_training.pid scripts/run_core_training.py
fi

echo
echo "중단: kill \$(cat $ROOT/logs/<name>.pid)"
