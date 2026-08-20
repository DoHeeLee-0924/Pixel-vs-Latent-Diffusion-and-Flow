#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""분할 실행된 Center Guidance 결과를 하나로 합친다.

원본(ratio 1.0~0.4)과 워커 p3/p2/p1(ratio 0.3/0.2/0.1)은 충돌을 피하려고
EXPERIMENT_NAME 과 결과 CSV 를 분리했다. 하이퍼파라미터는 완전히 동일하므로
합친 뒤 experiment_name 을 원래 값으로 되돌리면 원본과 같은 결과가 된다.

  python3 merge_center_v2_results.py --check    # 합치기 전 점검만
  python3 merge_center_v2_results.py --apply    # 병합 파일 생성
"""
import argparse
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(ROOT, "experiment_results")
BASE_NAME = "Center_DDPM_Generalized_100k_v2"
MAIN_CSV = os.path.join(RESULT_DIR, f"{BASE_NAME}_results.csv")
OUT_CSV = os.path.join(RESULT_DIR, f"{BASE_NAME}_merged_results.csv")

KEY = ["model", "ratio", "seed", "final_lambda", "guidance_mode",
       "max_steps", "ddim_steps", "rf_nfe", "n_eval_per_class"]


def load_all():
    parts = []
    if os.path.exists(MAIN_CSV):
        d = pd.read_csv(MAIN_CSV)
        d["_source"] = "main"
        parts.append(d)
    for f in sorted(glob.glob(os.path.join(RESULT_DIR, f"{BASE_NAME}_p*_results.csv"))):
        d = pd.read_csv(f)
        d["_source"] = os.path.basename(f).replace(f"{BASE_NAME}_", "").replace("_results.csv", "")
        parts.append(d)
    if not parts:
        raise SystemExit("합칠 CSV 가 없습니다.")
    return parts


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    parts = load_all()
    print("소스별 행 수")
    for d in parts:
        rs = sorted(d.ratio.round(2).unique())
        print(f"  {d._source.iloc[0]:<6} {len(d):>4}행  ratios={rs}")

    df = pd.concat(parts, ignore_index=True)

    # 하이퍼파라미터가 정말 동일한지 확인
    print("\n설정 일관성 점검")
    ok = True
    for col in ["max_steps", "ddim_steps", "rf_nfe", "n_eval_per_class", "n_paths"]:
        vals = sorted(df[col].dropna().unique().tolist())
        flag = "OK" if len(vals) == 1 else "불일치!"
        if len(vals) != 1:
            ok = False
        print(f"  {col:<18} {vals}  [{flag}]")
    modes = sorted(df.guidance_mode.unique().tolist())
    print(f"  {'guidance_mode':<18} {modes}")

    # 조건 중복 확인 (같은 조건을 두 소스가 학습했는지)
    dup = df[df.duplicated(KEY, keep=False)]
    print(f"\n중복 조건: {len(dup)}행")
    if len(dup):
        ok = False
        print(dup.groupby("_source").size().to_string())
        print(dup[KEY + ["_source"]].sort_values(KEY).head(20).to_string(index=False))

    # 커버리지
    print("\nratio별 수집 현황 (블록당 35)")
    cov = df.groupby(df.ratio.round(2)).size().sort_index(ascending=False)
    for r, n in cov.items():
        print(f"  ratio {r}: {n}/35 {'' if n == 35 else '  ← 미완'}")
    print(f"\n총 {len(df)}/350")

    if a.check:
        print("\n점검만 수행했습니다." if ok else "\n문제가 있습니다. 해결 후 --apply 하세요.")
        return

    if not ok:
        raise SystemExit("\n일관성/중복 문제가 있어 병합하지 않았습니다. --check 로 확인하세요.")

    out = df.drop(columns=["_source"]).copy()
    out["experiment_name"] = BASE_NAME       # 분할 태그 제거 -> 원본과 동일한 이름
    out = (out.drop_duplicates(subset=KEY, keep="last")
              .sort_values(["ratio", "seed", "model", "final_lambda"],
                           ascending=[False, True, True, True])
              .reset_index(drop=True))
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n병합 저장: {OUT_CSV}  ({len(out)}행)")
    print("주의: 분할 소스 CSV 는 지우지 말고 근거로 보존하세요.")


if __name__ == "__main__":
    main()
