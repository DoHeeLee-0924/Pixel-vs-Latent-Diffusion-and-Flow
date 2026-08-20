#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_long_center_ddpm_generalized_v2.py 를 '그리드 분할 워커'로 변형해 생성한다.

왜 필요한가
-----------
실행 중인 프로세스에 코어를 추가할 수는 없다. `umap_decode` 안의
`inverse_transform` 은 호출당 코어 1개만 쓰도록 하드코딩되어 있어
(`optimize_layout_inverse` 에 parallel 인자 자체가 없음) 스레드를 늘려도 소용없다.

따라서 코어를 더 쓰려면 **그리드를 쪼개 프로세스를 여러 개 띄우는 수밖에 없다.**

충돌을 피하기 위한 변형
----------------------
원본은 `save_generalized_rows()` 가 메모리의 rows 전체를 매번 CSV 에 덮어쓴다.
두 프로세스가 같은 CSV 를 쓰면 나중 것이 앞의 것을 지운다. 그래서 워커마다

  - EXPERIMENT_NAME 에 태그를 붙여 **모델 파일명**을 분리
  - 결과 CSV 를 분리
  - 담당 ratio 를 분리 (겹치는 조건을 아예 만들지 않음)

한다. 하이퍼파라미터는 원본과 완전히 동일하므로, 나중에 CSV 를 합치고
experiment_name 을 원래 값으로 되돌리면 원본과 같은 결과가 된다.

사용법
------
    python3 make_center_v2_worker.py                  # 워커 스크립트 생성
    WORKER_TAG=p3 WORKER_RATIOS=0.3 \
        python3 -u run_long_center_ddpm_v2_worker.py  # 실행
"""
import os
import re

SRC = "run_long_center_ddpm_generalized_v2.py"
DST = "run_long_center_ddpm_v2_worker.py"

s = open(SRC, encoding="utf-8").read()
orig_len = len(s)

# ---------------------------------------------------------------
# 1) EXPERIMENT_NAME 에 워커 태그를 붙인다 (모델 파일명이 분리됨)
# ---------------------------------------------------------------
old = 'EXPERIMENT_NAME = "Center_DDPM_Generalized_100k_v2"'
new = '''WORKER_TAG = os.environ.get("WORKER_TAG", "")
if not WORKER_TAG:
    raise SystemExit("WORKER_TAG 환경변수가 필요합니다 (예: WORKER_TAG=p3)")
EXPERIMENT_NAME = f"Center_DDPM_Generalized_100k_v2_{WORKER_TAG}"'''
assert s.count(old) == 1, "EXPERIMENT_NAME 패턴 불일치"
s = s.replace(old, new)

# ---------------------------------------------------------------
# 2) 결과 CSV 를 워커별로 분리 (원본은 파일명이 하드코딩되어 있음)
# ---------------------------------------------------------------
old = '''GENERALIZED_RESULT_CSV = (
    f"{RESULT_PATH}/Center_DDPM_Generalized_100k_v2_results.csv"
)'''
new = '''GENERALIZED_RESULT_CSV = (
    f"{RESULT_PATH}/{EXPERIMENT_NAME}_results.csv"
)'''
assert s.count(old) == 1, "GENERALIZED_RESULT_CSV 패턴 불일치"
s = s.replace(old, new)

old = '''HARD_DIGIT_RESULT_CSV = (
    f"{RESULT_PATH}/Center_DDPM_Generalized_100k_v2_hard_digit_results.csv"
)'''
new = '''HARD_DIGIT_RESULT_CSV = (
    f"{RESULT_PATH}/{EXPERIMENT_NAME}_hard_digit_results.csv"
)'''
assert s.count(old) == 1, "HARD_DIGIT_RESULT_CSV 패턴 불일치"
s = s.replace(old, new)

# ---------------------------------------------------------------
# 3) 담당 ratio 를 환경변수로 받는다
# ---------------------------------------------------------------
old = "RATIOS_FINAL = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]"
new = '''_r = os.environ.get("WORKER_RATIOS", "")
if not _r:
    raise SystemExit("WORKER_RATIOS 환경변수가 필요합니다 (예: WORKER_RATIOS=0.3,0.2)")
RATIOS_FINAL = [round(float(x), 2) for x in _r.split(",")]
print("[WORKER] tag:", WORKER_TAG, "| 담당 ratios:", RATIOS_FINAL)'''
assert s.count(old) == 1, "RATIOS_FINAL 패턴 불일치"
s = s.replace(old, new)

# ---------------------------------------------------------------
# 4) 사전 점검(pre-check) 비활성화
#    저장된 모델 4개를 매번 디코딩 평가하느라 시작에만 10분 넘게 걸린다.
#    워커는 본 실험만 돌면 되므로 건너뛴다.
# ---------------------------------------------------------------
old = "precheck_rows = []"
new = "precheck_models = []   # [WORKER] 시작 지연 방지를 위해 사전 점검 생략\nprecheck_rows = []"
assert s.count(old) == 1, "precheck 패턴 불일치"
s = s.replace(old, new)

# 사전 점검 결과 CSV 도 워커별로 분리 (빈 DataFrame 이 원본을 덮어쓰지 않도록)
old = 'precheck_out = f"{RESULT_PATH}/{EXPERIMENT_NAME}_precheck_saved_model_accuracy.csv"'
assert s.count(old) == 1
# EXPERIMENT_NAME 에 이미 태그가 붙어 있으므로 그대로 두면 자동 분리된다

# ---------------------------------------------------------------
# 5) 완료 마커도 워커별로 분리
# ---------------------------------------------------------------
old = 'marker_path = os.path.join(RESULT_PATH, "center_ddpm_generalized_v2.done.json")'
new = 'marker_path = os.path.join(RESULT_PATH, f"center_ddpm_generalized_v2_{WORKER_TAG}.done.json")'
assert s.count(old) == 1, "marker 패턴 불일치"
s = s.replace(old, new)

# ---------------------------------------------------------------
header = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ============================================================
# 자동 생성 파일 — 직접 수정하지 말 것.
# 생성: make_center_v2_worker.py   원본: run_long_center_ddpm_generalized_v2.py
#
# 원본과 다른 점 (그리드 분할 병렬 실행용):
#   - EXPERIMENT_NAME 에 WORKER_TAG 를 붙여 모델 파일명 분리
#   - 결과 CSV / 완료 마커 분리 (같은 CSV 를 두 프로세스가 덮어쓰는 사고 방지)
#   - 담당 ratio 를 WORKER_RATIOS 환경변수로 지정
#   - 사전 점검(pre-check) 생략
# 하이퍼파라미터는 원본과 완전히 동일하다.
# ============================================================
'''
s = s.split("\n", 2)[2]        # 원본 shebang/인코딩 줄 제거
s = header + s

open(DST, "w", encoding="utf-8").write(s)
print(f"생성: {DST}  ({orig_len} -> {len(s)} bytes)")

import ast
ast.parse(s)
print("문법 검사 통과")
