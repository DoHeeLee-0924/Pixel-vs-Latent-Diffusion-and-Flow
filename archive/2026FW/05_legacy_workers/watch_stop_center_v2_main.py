#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""원본 Center Guidance 실험(PID 952610)이 ratio 0.4 를 끝내면 자동으로 정지시킨다.

왜 필요한가
-----------
원본은 ratio 를 1.0 -> 0.1 순서로 도는데, 0.4 다음인 0.3 / 0.2 / 0.1 은
워커 p3 / p2 / p1 이 이미 담당하고 있다. 그대로 두면 같은 조건을 두 번 학습한다.

동작
----
결과 CSV 에서 ratio 0.4 의 행이 35개(= 1 RF + 1 DDPM_NoCenter + 5 CenterGuided
x 5 seed)가 되는 순간 SIGINT 를 보낸다. 결과는 모델 1개마다 CSV 에 저장되므로
이 시점에 멈춰도 유실이 없다.

주의
----
- SIGINT 는 numba 실행 중에는 즉시 반영되지 않고, 파이썬으로 제어가 돌아올 때
  KeyboardInterrupt 로 발생한다. 보통 수 분 이내.
- 정지 후 ratio 0.3 의 미완성 모델 파일이 남을 수 있으나, 워커 p3 는
  EXPERIMENT_NAME 이 달라 파일명이 겹치지 않으므로 영향 없다.
"""
import os
import signal
import sys
import time
from datetime import datetime

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(PROJECT_ROOT, "experiment_results",
                   "Center_DDPM_Generalized_100k_v2_results.csv")
MAIN_PID = int(os.environ.get("MAIN_PID", "952610"))
TARGET_RATIO = float(os.environ.get("TARGET_RATIO", "0.4"))
ROWS_PER_RATIO = 35          # 5 seed x (RF + DDPM_NoCenter + 5 CenterGuided)
POLL = int(os.environ.get("POLL_SEC", "300"))


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def log(msg):
    print(f"[{datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def main():
    log(f"감시 시작 | PID {MAIN_PID} | ratio {TARGET_RATIO} 가 "
        f"{ROWS_PER_RATIO}행이 되면 SIGINT")

    if not alive(MAIN_PID):
        log("대상 프로세스가 이미 없습니다. 종료.")
        return

    while True:
        if not alive(MAIN_PID):
            log("대상 프로세스가 스스로 종료되었습니다. 감시 종료.")
            return

        try:
            df = pd.read_csv(CSV)
            n = int((df.ratio.round(2) == TARGET_RATIO).sum())
            total = len(df)
        except Exception as e:      # 쓰기 도중 읽으면 깨질 수 있음 -> 다음 주기에 재시도
            log(f"CSV 읽기 실패(무시): {type(e).__name__}")
            time.sleep(POLL)
            continue

        log(f"ratio {TARGET_RATIO}: {n}/{ROWS_PER_RATIO}  (전체 {total}/350)")

        if n >= ROWS_PER_RATIO:
            log(f"ratio {TARGET_RATIO} 완료 확인. SIGINT 전송 -> PID {MAIN_PID}")
            os.kill(MAIN_PID, signal.SIGINT)

            for i in range(60):          # 최대 30분 대기
                time.sleep(30)
                if not alive(MAIN_PID):
                    log("정지 확인. 감시 종료.")
                    return
                if i in (10, 30):
                    log(f"아직 종료되지 않음({(i+1)*30}초). "
                        "numba 실행 구간이면 정상입니다. SIGINT 재전송.")
                    os.kill(MAIN_PID, signal.SIGINT)

            log("30분 내 종료되지 않았습니다. 수동 확인이 필요합니다"
                f" (kill -INT {MAIN_PID} 또는 kill {MAIN_PID}).")
            return

        time.sleep(POLL)


if __name__ == "__main__":
    main()
