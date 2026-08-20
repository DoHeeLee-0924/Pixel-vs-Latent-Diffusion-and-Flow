#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""truncation 대안 2종의 결과를 하나의 그림으로 합친다.

논문에 들어갈 문장은 결국 하나다 — **어느 곡선이 가장 위에 있는가.**

  곡선 A  사후 truncation        final_eval.csv        (기존)
  곡선 B  샘플링 시점 가이던스    sampling_guidance.csv (실험 2)
  곡선 C  코어 데이터 학습        core_training.csv     (실험 1)

셋이 겹치면 그것도 결과다 — "반경 제약을 어느 단계에 넣든 같은 trade-off 곡선
위를 움직일 뿐이며, 곡선을 올리는 것은 center guidance 뿐이다".

  python3 report_truncation_alternatives.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/home/ldh3122/SCLAB_2026FW"
RESULT, OUTDIR = f"{ROOT}/experiment_results", f"{ROOT}/report_outputs"
os.makedirs(OUTDIR, exist_ok=True)

_av = {f.name for f in fm.fontManager.ttflist}
for _c in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if _c in _av:
        plt.rcParams["font.family"] = _c
        plt.rcParams["axes.unicode_minus"] = False
        break

CLR = {"posthoc": "#8a8a86", "guided": "#eb6834", "core": "#2a78d6", "rand": "#1baf7a"}


def load(name):
    p = f"{RESULT}/{name}"
    return pd.read_csv(p) if os.path.exists(p) else None


fe, sg, ct = load("final_eval.csv"), load("sampling_guidance.csv"), load("core_training.csv")

# ======================================================================
# 1. 주 그림 — 정확도 vs 다양성, 세 방식의 곡선
# ======================================================================
PANELS = [("RF6", "RF λ=6"), ("DDPM6", "DDPM λ=6"),
          ("RF0", "RF λ=0"), ("DDPM0", "DDPM λ=0")]
fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
axes = axes.ravel()

for ax, (mk, title) in zip(axes, PANELS):
    # --- A. 사후 truncation (실험 2 CSV 안의 posthoc 행 = 같은 시드로 재현한 기준선)
    if sg is not None:
        g = sg[(sg.mkey == mk) & (sg["mode"].isin(["posthoc", "none"]))].sort_values("coverage")
        ax.plot(g.coverage, g.accuracy, "-o", color=CLR["posthoc"], lw=2, ms=7,
                label="A. 사후 truncation", zorder=3)
        # --- B. 샘플링 시점 가이던스: (s, sched) 조합별 곡선
        gd = sg[(sg.mkey == mk) & (sg["mode"] == "guided")].copy()
        if "gstop" not in gd.columns:
            gd["gstop"] = 1.0
        # gstop 별로 색을 나눈다 — 끝까지 거는 것(1.0)과 일찍 떼는 것의 차이가 요점
        shade = {1.0: "#f4a582", 0.9: "#eb6834", 0.75: "#a33603"}
        for (s, sched, gs), gg in gd.groupby(["s", "sched", "gstop"]):
            gg = gg.sort_values("coverage")
            ax.plot(gg.coverage, gg.accuracy, "--^" if sched == "ramp" else "--v",
                    color=shade.get(gs, CLR["guided"]), lw=1.1, ms=4.5, alpha=.7,
                    label=f"B. 가이던스 gstop={gs:g}" if (s, sched) == (0.5, "const") else None,
                    zorder=4)
    # --- C. 코어 학습 (truncation 없이 = 순수 학습 효과)
    if ct is not None:
        model = "RF" if mk.startswith("RF") else "DDPM"
        lam = 6.0 if mk.endswith("6") else 0.0
        c = ct[(ct.model == model) & (ct.center_lambda == lam) & (ct.trunc_q == "없음")]
        for dm in ("core", "rand"):
            cc = c[c.data_mode.isin([dm, "full"])]
            if cc.empty:
                continue
            m = (cc.groupby("q_train")[["accuracy", "coverage"]].mean()
                 .sort_values("coverage"))
            ax.plot(m.coverage, m.accuracy, "-s", color=CLR[dm], lw=2, ms=7,
                    label=f"C. 학습 데이터 {dm}", zorder=5)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("다양성  coverage", fontsize=10.5)
    ax.set_ylabel("정확도 (%)", fontsize=10.5)
    ax.grid(alpha=.25); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)

axes[0].legend(fontsize=8.5, loc="lower left", frameon=False, ncol=1)
fig.suptitle("반경 제약을 어느 단계에 넣는가 — 왼쪽 위로 갈수록 좋다", fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/truncation_alternatives_curves.png", dpi=150, bbox_inches="tight")
print("저장:", f"{OUTDIR}/truncation_alternatives_curves.png")

# ======================================================================
# 2. shell 아티팩트 — 사후 클리핑은 경계에 링을 만든다
# ======================================================================
if sg is not None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    d = sg[sg["mode"].isin(["posthoc", "guided"]) & sg.trunc_q.notna()]
    for mode, gg in d.groupby("mode"):
        m = gg.groupby("trunc_q").shell_frac.mean()
        ax.plot(m.index, m.values * 100, "-o" if mode == "posthoc" else "--^",
                color=CLR[mode], lw=2, ms=8,
                label="사후 truncation" if mode == "posthoc" else "샘플링 가이던스 (평균)")
    ax.invert_xaxis()
    ax.set_xlabel("truncation q (오른쪽이 강한 압축)", fontsize=10.5)
    ax.set_ylabel("경계 위 점의 비율 (%)\n|d/r − 1| < 0.02", fontsize=10.5)
    ax.set_title("사후 클리핑이 만드는 경계 shell — 실제 데이터에는 없는 구조", fontsize=12)
    ax.grid(alpha=.25); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(fontsize=9.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/truncation_shell_artifact.png", dpi=150, bbox_inches="tight")
    print("저장:", f"{OUTDIR}/truncation_shell_artifact.png")

    if "diverged_frac" in sg.columns:
        dv = sg[sg.diverged_frac.fillna(0) > 0]
        if not dv.empty:
            print("\n=== 발산한 조건 (매 스텝 강하게 당기면 궤적이 학습 분포 밖으로 나간다) ===")
            print(dv[["label", "trunc_q", "mode", "s", "sched",
                      "diverged_frac", "accuracy", "coverage"]].round(3).to_string(index=False))

# ======================================================================
# 3. 표 — core vs rand (실험 1 의 핵심 대조)
# ======================================================================
if ct is not None:
    t = (ct[ct.trunc_q == "없음"]
         .groupby(["model", "center_lambda", "q_train", "data_mode"])
         [["accuracy", "coverage", "n_train"]]
         .agg({"accuracy": ["mean", "std"], "coverage": "mean", "n_train": "mean"})
         .round(3))
    print("\n=== 실험 1: truncation 없이, core vs rand ===")
    print(t.to_string())
    t.to_csv(f"{OUTDIR}/core_vs_rand_summary.csv", encoding="utf-8-sig")

if sg is not None:
    # 대역별 max 끼리 비교하면 조건 수가 8배 많은 가이던스가 유리해진다
    # (다중비교 편향). 사후 곡선을 coverage 로 보간해 각 가이던스 점의
    # **수직 거리**를 재고, 분포 전체를 보고한다.
    print("\n=== 실험 2: 사후 truncation 곡선 대비 수직 이득 (Δ%p) ===")
    print("  Δ>0 = 같은 다양성에서 더 정확 = 곡선이 위로 올라감")
    detail = []
    for mk in sg.mkey.unique():
        g = sg[sg.mkey == mk]
        ph = g[g["mode"].isin(["posthoc", "none"])].sort_values("coverage")
        gd = g[g["mode"] == "guided"].copy()
        if ph.empty or gd.empty:
            continue
        lo, hi = ph.coverage.min(), ph.coverage.max()
        gd = gd[(gd.coverage >= lo) & (gd.coverage <= hi)]      # 외삽 금지
        if gd.empty:
            continue
        gd = gd[gd.accuracy.notna()]
        if gd.empty:
            continue
        gd["delta"] = gd.accuracy - np.interp(gd.coverage, ph.coverage, ph.accuracy)
        best = gd.loc[gd.delta.idxmax()]
        print(f"\n[{g.label.iloc[0]}]  비교 가능한 가이던스 점 {len(gd)}개")
        print(f"  Δ 중앙값 {gd.delta.median():+.2f}%p | 평균 {gd.delta.mean():+.2f}%p"
              f" | Δ>0 비율 {100*(gd.delta > 0).mean():.0f}%")
        print(f"  최고 조건: q={best.trunc_q:g} s={best.s:g} {best.sched}"
              f" → acc {best.accuracy:.1f}% cov {best.coverage:.3f} (Δ {best.delta:+.2f}%p)")
        for sched, gg in gd.groupby("sched"):
            print(f"    {sched:>5} 스케줄: Δ 중앙값 {gg.delta.median():+.2f}%p")
        if "gstop" in gd.columns:
            for gs, gg in gd.groupby("gstop"):
                print(f"    gstop={gs:<5g}: Δ 중앙값 {gg.delta.median():+.2f}%p"
                      f"  shell {gg.shell_frac.mean()*100:5.1f}%")
        detail.append(gd.assign(mkey=mk))
    if detail:
        pd.concat(detail).to_csv(f"{OUTDIR}/guidance_vs_posthoc_delta.csv",
                                 index=False, encoding="utf-8-sig")
        print(f"\n저장: {OUTDIR}/guidance_vs_posthoc_delta.csv")
