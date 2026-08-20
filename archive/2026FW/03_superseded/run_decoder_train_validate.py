#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2026.08.06_umap_decoder_gpu.ipynb 의 학습·검증 단계를 백그라운드로 실행한다.

학습쌍 생성(CPU 병목)은 gen_decoder_pairs_parallel.py 가 담당하고,
이 스크립트는 그것이 끝나기를 기다렸다가 나머지(전부 GPU)를 이어서 돌린다.

  1) gen_decoder_pairs_parallel.py 종료 대기
  2) 노트북의 코드 셀을 순서대로 실행 (RUN_GENERATE_PAIRS=False 로 강제)
  3) 디코더 학습 -> 픽셀 검증 -> 다운스트림 검증 -> 속도 벤치 -> 판정
  4) 결과 CSV 저장

사용법:
    nohup python3 -u run_decoder_train_validate.py > logs/decoder_train.log 2>&1 &
    python3 run_decoder_train_validate.py --no-wait     # 대기 없이 바로 실행
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")           # 헤드리스: 그림은 파일로만 저장

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(PROJECT_ROOT, "2026.08.06_umap_decoder_gpu.ipynb")
FIG_DIR = os.path.join(PROJECT_ROOT, "report_outputs")
GEN_SCRIPT = "gen_decoder_pairs_parallel.py"


def generator_running():
    r = subprocess.run(["pgrep", "-f", GEN_SCRIPT],
                       capture_output=True, text=True)
    return r.returncode == 0


def wait_for_generator(poll=60):
    if not generator_running():
        print("학습쌍 생성기: 이미 종료됨", flush=True)
        return
    print("학습쌍 생성기가 아직 실행 중입니다. 완료를 기다립니다...", flush=True)
    t0 = time.time()
    while generator_running():
        time.sleep(poll)
        n = subprocess.run(
            [sys.executable, os.path.join(PROJECT_ROOT, GEN_SCRIPT), "--status"],
            capture_output=True, text=True,
        ).stdout.strip()
        print(f"  [{(time.time()-t0)/60:5.1f}분] {n}", flush=True)
    print("학습쌍 생성 완료.\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-wait", action="store_true", help="생성기 종료를 기다리지 않음")
    a = ap.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    if not a.no_wait:
        wait_for_generator()

    nb = json.load(open(NOTEBOOK, encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    print(f"노트북 코드 셀 {len(cells)}개 실행\n" + "=" * 70, flush=True)

    # display() 는 표를 문자열로 찍고, plt.show() 는 파일로 저장한다
    figs = []

    def _display(obj):
        try:
            print(obj.to_string() if hasattr(obj, "to_string") else obj, flush=True)
        except Exception:
            print(obj, flush=True)

    import matplotlib.pyplot as plt

    def _show():
        p = os.path.join(FIG_DIR, f"decoder_fig_{len(figs)}.png")
        plt.savefig(p, dpi=110, bbox_inches="tight")
        figs.append(p)
        plt.close()
        print(f"  [그림 저장] {p}", flush=True)

    plt.show = _show
    g = {"display": _display, "__name__": "__main__"}

    for i, c in enumerate(cells):
        src = "".join(c["source"])
        t0 = time.time()
        print(f"\n--- 코드셀 {i} ---", flush=True)
        try:
            exec(compile(src, f"cell{i}", "exec"), g)
        except Exception as e:
            import traceback
            print(f"[실패] 셀 {i}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            sys.exit(1)
        print(f"--- 셀 {i} 완료 ({time.time()-t0:.1f}s) ---", flush=True)

        # 셀 0 실행 직후 생성 단계를 끈다 (생성은 병렬 스크립트가 이미 처리)
        if i == 0:
            g["RUN_GENERATE_PAIRS"] = False
            print("  → RUN_GENERATE_PAIRS = False 로 강제 (병렬 스크립트가 이미 생성)",
                  flush=True)

    print("\n" + "=" * 70)
    print("완료. 저장된 그림:", figs, flush=True)
    if "RESULT_CSV" in g and os.path.exists(g["RESULT_CSV"]):
        print("판정 결과:", g["RESULT_CSV"], flush=True)


if __name__ == "__main__":
    main()
