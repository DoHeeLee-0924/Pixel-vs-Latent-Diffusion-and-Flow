#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_long_reduced_lambda_experiments.py 를 ratio 분할 워커로 변환한다.

stale 10k 24조건 재학습을 ratio 1.0 / 0.5 / 0.1 세 갈래로 병렬 실행하기 위한 것.
(make_center_v2_worker.py 와 같은 방식)

핵심: 워커마다 결과 CSV 를 분리한다. 같은 CSV 를 여러 프로세스가 쓰면
save_experiment_rows() 가 각자 메모리의 rows 로 파일 전체를 덮어쓰기 때문에
서로의 결과를 지운다.

  python3 make_reduced_lambda_worker.py          # 워커 스크립트 생성
  WORKER_TAG=r10 WORKER_RATIOS=1.0 python3 -u run_reduced_lambda_worker.py
"""
import os
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "run_long_reduced_lambda_experiments.py")
DST = os.path.join(ROOT, "run_reduced_lambda_worker.py")

OLD_CSV = 'GENERALIZATION_RESULT_CSV = f"{RESULT_PATH}/generalization_repeated_results.csv"'
NEW_CSV = '''WORKER_TAG = os.environ.get("WORKER_TAG", "")
_r = os.environ.get("WORKER_RATIOS", "")
if not WORKER_TAG or not _r:
    raise SystemExit("WORKER_TAG / WORKER_RATIOS 환경변수가 필요합니다 "
                     "(예: WORKER_TAG=r10 WORKER_RATIOS=1.0)")
WORKER_RATIOS_LIST = [round(float(x), 1) for x in _r.split(",")]
print("[WORKER] tag:", WORKER_TAG, "| 담당 ratios:", WORKER_RATIOS_LIST, flush=True)

# 워커별 CSV 분리 (동시 쓰기로 서로 덮어쓰는 것을 막는다)
GENERALIZATION_RESULT_CSV = f"{RESULT_PATH}/generalization_repeated_results_{WORKER_TAG}.csv"'''

OLD_RATIOS = "        ratios = [round(float(x), 1) for x in np.arange(1.0, 0.0, -0.1)]"
NEW_RATIOS = "        ratios = WORKER_RATIOS_LIST   # ← WORKER_RATIOS 환경변수로 지정"


def main():
    src = open(SRC, encoding="utf-8").read()

    for old in (OLD_CSV, OLD_RATIOS):
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"치환 대상이 {n}번 발견됨 (1이어야 함):\n  {old[:70]}")

    out = src.replace(OLD_CSV, NEW_CSV).replace(OLD_RATIOS, NEW_RATIOS)

    if os.path.exists(DST):
        shutil.copy2(DST, DST + ".bak")
    with open(DST, "w", encoding="utf-8") as f:
        f.write(out)

    print("생성:", DST)
    print("\n실행 예:")
    for tag, r in (("r10", "1.0"), ("r05", "0.5"), ("r01", "0.1")):
        print(f"  WORKER_TAG={tag} WORKER_RATIOS={r} python3 -u run_reduced_lambda_worker.py")


if __name__ == "__main__":
    main()
