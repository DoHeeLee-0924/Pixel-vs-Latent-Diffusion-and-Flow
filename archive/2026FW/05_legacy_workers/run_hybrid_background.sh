#!/usr/bin/env bash
set -e

JOB="${1:-}"
GPU_ID="${2:-0}"
PROJECT_ROOT="${3:-$(pwd)}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

case "$JOB" in
  reduced)
    SCRIPT="$SCRIPT_DIR/run_long_reduced_lambda_experiments.py"
    NAME="reduced_lambda_experiments"
    ;;
  center)
    SCRIPT="$SCRIPT_DIR/run_long_center_ddpm_generalized_v2.py"
    NAME="center_ddpm_generalized_v2"
    ;;
  *)
    echo "Usage: $0 {reduced|center} [GPU_ID] [PROJECT_ROOT]"
    exit 1
    ;;
esac

LOG_FILE="$LOG_DIR/${NAME}_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/${NAME}.pid"

EXPERIMENT_ROOT="$PROJECT_ROOT" CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 MPLBACKEND=Agg nohup python -u "$SCRIPT" > "$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "started: $NAME"
echo "pid: $PID"
echo "log: $LOG_FILE"
echo "pid file: $PID_FILE"
