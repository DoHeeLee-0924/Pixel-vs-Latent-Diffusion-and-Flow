#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""results/sampler_summary.csv — 한 장짜리 요약표. 한 줄 = 한 run.

결정론 샘플러 ↔ 규약(확률) 샘플러를 나란히 놓고, 천장까지 남은 여유 중 몇 %를
회복했는지까지 계산한다. 노트북을 열지 않고 숫자만 볼 때 쓴다.

★ 천장은 **같은 CSV 의 `recon` 줄**(pixel 은 `real`)을 쓴다. 공간 이름으로 다른 표
  (`ceilings_test.csv`)를 찾아 맞추면 `+KL` 변종에서 비고, 전역PCA 처럼 이름 규칙이
  다른 공간에서도 어긋난다.
"""
import csv
import glob
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PROTOCOL = {"diffusion": ("_ddpm", "eta=1 (DDPM)"),
            "flow": ("_euler_sde_c0.76", "churn=0.760")}
ALT_FLOW = "_euler_sde_c0.613"


def rows_of(p):
    if not os.path.exists(p):
        return {}
    return {r["kind"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))
            if r["cls"] == "ALL"}


def main():
    res = []
    for f in sorted(glob.glob(f"{R}/cnn_*.csv")):
        b = os.path.basename(f)[4:-4]
        if any(x in b for x in ["_ddpm", "_euler_sde", "_w"]):
            continue                                   # 결정론(기본 샘플러) 파일만 훑는다
        D = rows_of(f)
        if "gen" not in D:
            continue
        d = D["gen"]
        sfx, knob = PROTOCOL[d["method"]]
        S = rows_of(f"{R}/cnn_{b}{sfx}.csv")
        if "gen" not in S:
            print(f"[건너뜀] {b} — 규약 샘플러 결과가 없다")
            continue
        alt = rows_of(f"{R}/cnn_{b}{ALT_FLOW}.csv").get("gen")
        cl = float((D.get("recon") or D["real"])["acc"]) * 100
        det, sto = float(d["acc"]) * 100, float(S["gen"]["acc"]) * 100
        room = cl - det
        res.append(dict(
            데이터셋=d["dataset"], 공간=d["space"], 공간종류=d["space_kind"],
            방법=d["method"], 예산="같은 시간" if "_tm_" in b else "같은 step",
            압축=d["compression"], run=b, 규약샘플러=knob,
            결정론_정확도=round(det, 2), 결정론_unknown=round(float(d["unknown"]) * 100, 2),
            확률_정확도=round(sto, 2), 확률_unknown=round(float(S["gen"]["unknown"]) * 100, 2),
            이득=round(sto - det, 2),
            flow_c0613=round(float(alt["acc"]) * 100, 2) if alt else "",
            천장=round(cl, 2), 남은여유=round(room, 2),
            회복률=round((sto - det) / room * 100, 1) if room > 0.05 else "천장초과/포화"))
    out = f"{R}/sampler_summary.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    g = [r["이득"] for r in res]
    print(f"저장: {out} ({len(res)}줄) · 개선 {sum(x > 0 for x in g)}/{len(g)} · "
          f"평균 {sum(g)/len(g):+.2f}%p")


if __name__ == "__main__":
    main()
