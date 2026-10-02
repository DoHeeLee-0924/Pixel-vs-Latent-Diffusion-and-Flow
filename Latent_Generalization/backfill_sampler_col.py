#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""기존 results/cnn_*.csv 에 `sampler`·`churn` 열을 채운다 (1회성, 2026-09-23).

왜 필요한가
-----------
`evalcnn.py` 는 조건이 다르면 **파일명**에 접미사를 붙여 따로 남겼지만
(`_ddpm`, `_euler_sde_c0.76`), **파일 안에는** 어느 샘플러였는지 적지 않았다.
`common.py:load()` 가 `cnn_*.csv` 를 통째로 concat 하므로, 같은 `run` 값에
서로 다른 샘플러의 줄이 2~3개씩 겹쳐 들어간다 — 표·그림이 조용히 섞인다.

숫자는 건드리지 않는다. **파일명에 이미 있는 정보**를 열로 옮길 뿐이다.
"""
import glob
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = {"diffusion": "ddim", "flow": "euler"}      # gm/sampling.py DEFAULT_SAMPLER


def parse(fname, method):
    """파일명 접미사 → (sampler, churn). 접미사가 없으면 그 방법의 기본 샘플러."""
    b = os.path.basename(fname)[4:-4]                 # cnn_ ... .csv
    m = re.search(r"_(ddpm|ddim|euler_sde|euler|heun|midpoint|rk4)(?:_c([0-9.]+))?", b)
    if not m:
        return DEFAULT[method], float("nan")
    return m.group(1), float(m.group(2)) if m.group(2) else float("nan")


def main():
    fs = sorted(glob.glob(f"{HERE}/results/cnn_*.csv"))
    done = skip = 0
    for f in fs:
        d = pd.read_csv(f, encoding="utf-8-sig")
        if "sampler" in d.columns and d.sampler.notna().all():
            skip += 1
            continue
        method = d.method.iloc[0]
        samp, churn = parse(f, method)
        d["sampler"] = samp
        d["churn"] = churn
        d.to_csv(f, index=False, encoding="utf-8-sig")
        print(f"  {os.path.basename(f):<62} → {samp}"
              + (f" churn={churn:g}" if churn == churn else ""))
        done += 1
    print(f"\n채움 {done}개 · 이미 있어 건너뜀 {skip}개 · 전체 {len(fs)}개")


if __name__ == "__main__":
    main()
