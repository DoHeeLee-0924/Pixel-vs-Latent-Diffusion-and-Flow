#!/usr/bin/env bash
# ============================================================
# RadiusHinge 본 실험(FULL) 백그라운드 실행기
#
#   ./launch_radius_hinge_full.sh          # 즉시 시작
#   ./launch_radius_hinge_full.sh --wait   # 파일럿이 끝나면 이어서 시작
#
# 중단 후 재실행하면 CSV/체크포인트를 보고 끝난 조건은 [SKIP] 하고 이어간다.
# ============================================================
set -u

ROOT="/home/ldh3122/SCLAB_2026FW"
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
SCRIPT="run_radius_hinge_full.py"
PILOT_PID_FILE="$ROOT/logs/radius_hinge_pilot.pid"
FULL_PID_FILE="$ROOT/logs/radius_hinge_full.pid"

cd "$ROOT" || exit 1

# --- 이미 돌고 있으면 중복 실행 방지 ---
if [ -f "$FULL_PID_FILE" ] && kill -0 "$(cat "$FULL_PID_FILE")" 2>/dev/null; then
    echo "[ABORT] FULL 이 이미 실행 중입니다 (PID $(cat "$FULL_PID_FILE"))."
    exit 1
fi

# --- --wait: 파일럿 종료까지 대기 ---
if [ "${1:-}" = "--wait" ]; then
    if [ -f "$PILOT_PID_FILE" ]; then
        PPID_=$(cat "$PILOT_PID_FILE")
        if kill -0 "$PPID_" 2>/dev/null; then
            echo "[WAIT] 파일럿(PID $PPID_) 종료 대기 중... $(date '+%m-%d %H:%M:%S')"
            while kill -0 "$PPID_" 2>/dev/null; do sleep 60; done
            echo "[WAIT] 파일럿 종료 확인. $(date '+%m-%d %H:%M:%S')"
        else
            echo "[WAIT] 파일럿은 이미 종료된 상태입니다."
        fi
    else
        echo "[WAIT] 파일럿 PID 파일이 없습니다. 바로 시작합니다."
    fi
fi

TS=$(date +%Y%m%d_%H%M%S)
LOG="logs/radius_hinge_full_${TS}.log"

# GPU 1 전용 + CPU 스레드 제한 (서버가 chufmakoreaackr 작업으로 과부하 상태)
CUDA_VISIBLE_DEVICES=1 \
MPLBACKEND=Agg \
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
NUMEXPR_NUM_THREADS=8 NUMBA_NUM_THREADS=8 \
nohup "$PY" -u "$SCRIPT" > "$LOG" 2>&1 &

FPID=$!
disown
echo "$FPID" > "$FULL_PID_FILE"

echo "[START] $(date '+%m-%d %H:%M:%S')"
echo "  PID : $FPID"
echo "  LOG : $ROOT/$LOG"
echo "  진행: tail -f $ROOT/$LOG"
echo "  중단: kill $FPID"
