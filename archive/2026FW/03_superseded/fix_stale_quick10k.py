#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
7/24 QUICK_MODE(max_steps=10000, n_eval_per_class=20) 결과 24행이
generalization_repeated_results.csv 에 100k 최종 결과와 섞여 들어간 문제를 정리한다.

원인:
    run_long_reduced_lambda_experiments.py 의 make_condition_key() 가
    (model, ratio, base_weight, final_mult, seed) 만 키로 쓰고 max_steps 를
    포함하지 않아, 10k 결과가 "완료"로 인식되어 100k 재학습이 skip 되었다.

사용 순서:
    1) python3 fix_stale_quick10k.py --status
         진행 상황 확인 (언제 무엇을 하면 되는지 알려준다)

    2) B 종료 후 (experiment_results/reduced_lambda_experiments.done.json 생성 후)
       python3 fix_stale_quick10k.py --clean
         CSV 에서 stale 24행 제거 (원본은 자동 백업)

    3) python3 -u run_long_reduced_lambda_experiments.py
         제거된 24개 조건만 100k 로 재학습된다 (약 1일)

    4) python3 fix_stale_quick10k.py --verify
         24개 조건이 100k 로 재생성되었는지 확인

    5) python3 fix_stale_quick10k.py --drop-quarantine
         검증 통과 시 격리해 둔 *.pt.stale10k 24개를 삭제
"""
import os
import sys
import json
import shutil
import argparse
import datetime as dt

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(ROOT, "experiment_results", "generalization_repeated_results.csv")
QUARANTINE = os.path.join(ROOT, "experiment_results", "stale_quick10k_quarantine.json")
DONE_MARKER = os.path.join(ROOT, "experiment_results", "reduced_lambda_experiments.done.json")
SAVE_DIR = os.path.join(ROOT, "saved_models")

# 7/24 QUICK_MODE 설정
QUICK_RATIOS = {1.0, 0.5, 0.1}
QUICK_SEEDS = {0, 42}
QUICK_LAMBDAS = {1.2, 1.5, 1.8}
CUTOFF = dt.datetime(2026, 7, 24, 14, 0)


def load_quarantine():
    if not os.path.exists(QUARANTINE):
        sys.exit(f"격리 목록이 없습니다: {QUARANTINE}")
    with open(QUARANTINE, encoding="utf-8") as f:
        return json.load(f)["items"]


def stale_mask(df):
    """CSV 행 중 QUICK_MODE 조합에 해당하는 것을 표시한다."""
    is_quick_combo = df.ratio.round(1).isin(QUICK_RATIOS) & df.seed.isin(QUICK_SEEDS)
    is_rf = df.model == "RF_NoCenter"
    is_quick_lambda = df.final_effective_lambda.round(1).isin(QUICK_LAMBDAS)
    return is_quick_combo & (is_rf | is_quick_lambda)


def running():
    """B 스크립트가 아직 돌고 있는지.

    NOTE: 패턴을 그대로 쓰면 pgrep 을 띄운 sh 의 커맨드라인에도 같은 문자열이
    들어 있어 '자기 자신'이 매칭되고, 항상 실행 중으로 오탐한다.
    첫 글자를 [r] 로 감싸면 sh 커맨드라인은 "[r]un_long..." 이라
    정규식 "run_long..." 과 매칭되지 않아 오탐이 사라진다.
    """
    return os.system(
        "pgrep -f '[r]un_long_reduced_lambda_experiments\\.py' > /dev/null 2>&1"
    ) == 0


def cmd_status():
    items = load_quarantine()
    alive = running()
    df = pd.read_csv(CSV)
    stale = df[stale_mask(df)]

    print("=" * 70)
    print("격리된 10k 모델 파일 :", sum(os.path.exists(i["file"]) for i in items), "/", len(items))
    print("CSV 총 행           :", len(df))
    print("CSV 내 stale 후보 행 :", len(stale))
    print("B 스크립트 실행 중   :", "예" if alive else "아니오")
    print("완료 마커           :", "있음" if os.path.exists(DONE_MARKER) else "없음")
    print("=" * 70)

    if alive or not os.path.exists(DONE_MARKER):
        print("\n→ 아직 B 실행 중입니다. 종료될 때까지 기다리세요.")
        print("  (지금 CSV 를 고쳐도 실행 중 프로세스가 메모리 내용으로 덮어씁니다)")
        return

    if len(stale):
        print("\n→ 다음 단계: python3 fix_stale_quick10k.py --clean")
    else:
        print("\n→ CSV 는 이미 정리되었습니다. --verify 로 재학습 결과를 확인하세요.")


def cmd_clean():
    if running():
        sys.exit("B 스크립트가 아직 실행 중입니다. 종료 후 다시 실행하세요.")
    if not os.path.exists(DONE_MARKER):
        sys.exit(f"완료 마커가 없습니다: {DONE_MARKER}\nB 가 정상 종료되었는지 확인하세요.")

    df = pd.read_csv(CSV)
    mask = stale_mask(df)
    n = int(mask.sum())
    if n == 0:
        print("제거할 stale 행이 없습니다.")
        return

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = CSV.replace(".csv", f"_before_stale_removal_{stamp}.csv")
    shutil.copy2(CSV, backup)
    print("백업 생성:", backup)

    print(f"\n제거할 {n}행:")
    print(df[mask][["model", "ratio", "seed", "final_effective_lambda", "accuracy"]]
          .sort_values(["ratio", "seed", "final_effective_lambda"]).to_string(index=False))

    df[~mask].to_csv(CSV, index=False, encoding="utf-8-sig")
    print(f"\n{len(df)} → {len(df) - n} 행으로 정리 완료.")
    print("다음 단계: python3 -u run_long_reduced_lambda_experiments.py")


def cmd_verify():
    items = load_quarantine()
    df = pd.read_csv(CSV)
    ok, missing, still_old = 0, [], []

    for it in items:
        m = (
            (df.model == it["model"])
            & (df.ratio.round(2) == round(it["ratio"], 2))
            & (df.seed == it["seed"])
        )
        if it["model"] != "RF_NoCenter":
            m &= df.final_effective_lambda.round(3) == round(it["lambda"], 3)

        sub = df[m]
        label = f"{it['model']} ratio={it['ratio']} seed={it['seed']} lam={it['lambda']}"
        if len(sub) == 0:
            missing.append(label)
            continue
        if not os.path.exists(it["orig"]):
            missing.append(label + "  (모델 파일 없음)")
            continue
        mt = dt.datetime.fromtimestamp(os.path.getmtime(it["orig"]))
        if mt < CUTOFF:
            still_old.append(label)
            continue
        ok += 1
        print(f"  [OK] {label:<58} acc {it['accuracy_10k']:.1f}(10k) → "
              f"{sub.accuracy.iloc[0]:.1f}(100k)   {mt:%m-%d %H:%M}")

    print(f"\n재학습 확인: {ok}/{len(items)}")
    for label in missing:
        print("  [MISSING]", label)
    for label in still_old:
        print("  [STILL 10k]", label)

    if ok == len(items):
        print("\n전부 100k 로 재생성되었습니다.")
        print("다음 단계: python3 fix_stale_quick10k.py --drop-quarantine")
    else:
        print("\n아직 완료되지 않았습니다. 재학습이 끝난 뒤 다시 확인하세요.")


def cmd_drop_quarantine():
    items = load_quarantine()
    df = pd.read_csv(CSV)

    # 검증을 통과하지 못하면 삭제하지 않는다
    for it in items:
        if not os.path.exists(it["orig"]):
            sys.exit(f"재학습된 모델이 없습니다: {it['orig']}\n먼저 --verify 를 통과시키세요.")
        if dt.datetime.fromtimestamp(os.path.getmtime(it["orig"])) < CUTOFF:
            sys.exit(f"아직 10k 파일입니다: {it['orig']}\n먼저 --verify 를 통과시키세요.")

    removed = 0
    for it in items:
        if os.path.exists(it["file"]):
            os.remove(it["file"])
            removed += 1
    print(f"격리 파일 {removed}개 삭제 완료.")
    print("stale_quick10k_quarantine.json 은 기록용으로 남겨둡니다.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true", help="현재 상태와 다음 단계 안내")
    g.add_argument("--clean", action="store_true", help="CSV 에서 stale 24행 제거 (B 종료 후)")
    g.add_argument("--verify", action="store_true", help="24개 조건이 100k 로 재학습됐는지 확인")
    g.add_argument("--drop-quarantine", action="store_true", help="검증 통과 시 격리 파일 삭제")
    a = ap.parse_args()

    if a.status:
        cmd_status()
    elif a.clean:
        cmd_clean()
    elif a.verify:
        cmd_verify()
    elif a.drop_quarantine:
        cmd_drop_quarantine()


if __name__ == "__main__":
    main()
