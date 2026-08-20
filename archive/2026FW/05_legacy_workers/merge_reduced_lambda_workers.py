#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ratio 분할 워커(r10/r05/r01)가 만든 결과를 본 CSV 로 되돌린다.

각 워커 CSV 는 실행 전 본 CSV(376행)를 복사해 두었으므로,
'본 CSV 에 없는 키' 만 뽑으면 그것이 이번에 새로 학습된 행이다.

  python3 merge_reduced_lambda_workers.py --check   # 점검만
  python3 merge_reduced_lambda_workers.py --apply   # 본 CSV 에 반영
"""
import argparse
import datetime as dt
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(ROOT, "experiment_results")
MAIN = os.path.join(RD, "generalization_repeated_results.csv")
TAGS = ["r10", "r05", "r01"]

# run_long_reduced_lambda_experiments.make_condition_key 와 같은 정의여야 한다.
KEY = ["model", "ratio", "center_base_weight", "center_final_mult", "seed",
       "max_steps", "n_eval_per_class"]

EXPECTED_NEW = 24          # stale 10k 로 지워졌던 조건 수
EXPECTED_TOTAL = 400       # 10 ratio x 5 seed x (RF 1 + lambda 7)


def keyset(df):
    return set(map(tuple, df[KEY].round(6).values))


def collect():
    main = pd.read_csv(MAIN)
    base = keyset(main)
    new_parts, report = [], []

    for tag in TAGS:
        p = os.path.join(RD, f"generalization_repeated_results_{tag}.csv")
        if not os.path.exists(p):
            report.append((tag, "CSV 없음", 0))
            continue
        w = pd.read_csv(p)
        fresh = w[[k not in base for k in map(tuple, w[KEY].round(6).values)]]
        report.append((tag, f"{len(w)}행", len(fresh)))
        if len(fresh):
            new_parts.append(fresh)

    new = pd.concat(new_parts, ignore_index=True) if new_parts else pd.DataFrame()
    return main, new, report


def main_fn():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    main, new, report = collect()

    print("본 CSV:", len(main), "행")
    for tag, size, n in report:
        print(f"  {tag}: {size} | 신규 {n}행")
    print("\n신규 합계:", len(new), "행")

    if len(new):
        cols = ["model", "ratio", "seed", "final_effective_lambda", "accuracy", "max_steps"]
        print(new[cols].sort_values(["ratio", "seed", "final_effective_lambda"]).to_string(index=False))

    ok = True
    if len(new) != EXPECTED_NEW:
        print(f"\n[WARN] 신규 {len(new)}행 — {EXPECTED_NEW}행이어야 합니다.")
        ok = False
    if len(new) and (new.max_steps != 100000).any():
        print("\n[WARN] max_steps 가 100000 이 아닌 신규 행이 있습니다.")
        ok = False
    if len(new) and (new.accuracy < 70).any():
        print("\n[WARN] accuracy 70% 미만 행이 있습니다 (10k 결과 재혼입 의심).")
        ok = False

    merged = pd.concat([main, new], ignore_index=True).drop_duplicates(subset=KEY, keep="last")
    print(f"\n병합 후: {len(merged)}행 (기대 {EXPECTED_TOTAL})")
    if len(merged) != EXPECTED_TOTAL:
        print("[WARN] 기대 행수와 다릅니다.")
        ok = False

    if a.check:
        print("\n→ 이상 없음. --apply 하세요." if ok else "\n→ 문제가 있습니다. 확인 후 --apply 하세요.")
        return

    if not ok:
        raise SystemExit("\n경고가 있어 병합하지 않았습니다. --check 로 확인하세요.")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = MAIN.replace(".csv", f"_before_worker_merge_{stamp}.csv")
    shutil.copy2(MAIN, bak)
    print("\n백업:", bak)

    merged = merged.sort_values(["ratio", "model", "final_effective_lambda", "seed"],
                                ascending=[False, True, True, True]).reset_index(drop=True)
    merged.to_csv(MAIN, index=False, encoding="utf-8-sig")
    print(f"병합 완료: {len(main)} → {len(merged)}행")
    print("다음: python3 fix_stale_quick10k.py --verify")


if __name__ == "__main__":
    main_fn()
