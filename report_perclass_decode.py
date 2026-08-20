#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""클래스별 디코딩 — 천장은 어디서 무너지는가

집계 천장(Fashion 76.4%, CIFAR 16.7%)은 클래스 평균일 뿐이다.
클래스 단위로 쪼개면 두 데이터셋이 전혀 다른 방식으로 무너진다.

  Fashion : 무너지는 클래스가 정해져 있고, **국소 평균 닫힘이 그것을 예측**한다 (r=+0.94)
  CIFAR   : 거의 전 클래스가 균일하게 무너지고, purity 는 **아무것도 예측 못 한다** (r=+0.15, n.s.)

입력: experiment_results/{fashion,cifar}_perclass_decode.csv
출력: report_outputs/viz_perclass_decode.png, viz_perclass_predictor.png

  python3 report_perclass_decode.py
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from scipy import stats

ROOT=Path(os.environ.get("EXPERIMENT_ROOT","/home/ldh3122/SCLAB_2026FW")).resolve()
RESULT=ROOT/"experiment_results"; REPORT=ROOT/"report_outputs"; REPORT.mkdir(exist_ok=True)
for c in ("Noto Sans CJK KR","Noto Sans CJK JP","NanumGothic"):
    if c in {f.name for f in fm.fontManager.ttflist}:
        plt.rcParams["font.family"]=c; break
plt.rcParams["axes.unicode_minus"]=False
PX,LT,AC="#8a8a86","#2a78d6","#eb6834"

FA=pd.read_csv(RESULT/"fashion_perclass_decode.csv",encoding="utf-8-sig").sort_values("복원",ascending=False)
CI=pd.read_csv(RESULT/"cifar_perclass_decode.csv",encoding="utf-8-sig").sort_values("복원",ascending=False)

def bare(ax):
    ax.grid(alpha=.25,axis="y"); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)

# ── 그림 1: 클래스별 실제 vs 복원 ──────────────────────────────────────────
fig,axes=plt.subplots(2,1,figsize=(12,8.4))
for ax,(d,name,ceil) in zip(axes,[(FA,"Fashion-MNIST",76.4),(CI,"CIFAR-10",16.7)]):
    x=np.arange(len(d)); w=0.38
    ax.bar(x-w/2,d.실제,w,color=PX,label="실제 이미지 (디코딩 없음)")
    ax.bar(x+w/2,d.복원,w,color=LT,label="UMAP 잠재 → 디코더 복원")
    for i,(a,b) in enumerate(zip(d.실제,d.복원)):
        ax.text(i+w/2,b+1.6,f"{b:.0f}",ha="center",fontsize=9,color=LT,fontweight="bold")
        ax.annotate("",xy=(i+w/2,b),xytext=(i-w/2,a),
                    arrowprops=dict(arrowstyle="-",lw=.9,ls=":",color="#b0b0ac"))
    ax.axhline(ceil,ls="--",lw=1.3,color=AC)
    ax.text(len(d)-.4,ceil+2.2,f"집계 천장 {ceil:.1f}%",ha="right",fontsize=9.5,color=AC)
    ax.set_xticks(x); ax.set_xticklabels(d.name,fontsize=10.5)
    ax.set_ylabel("분류 정확도 (%)",fontsize=10.5); ax.set_ylim(0,108)
    ax.set_title(f"{name} — 복원 정확도 {d.복원.min():.1f}~{d.복원.max():.1f}%  "
                 f"(클래스 간 {d.복원.max()-d.복원.min():.0f}%p 격차)",fontsize=12)
    ax.legend(fontsize=9.5,frameon=False,loc="lower left"); bare(ax)
fig.suptitle("천장은 클래스 평균일 뿐 — Fashion 은 특정 클래스만, CIFAR 는 거의 전부 무너진다",
             fontsize=13.5,y=1.005)
plt.tight_layout(); plt.savefig(REPORT/"viz_perclass_decode.png",dpi=150,bbox_inches="tight"); plt.close()

# ── 그림 2: 무엇이 클래스별 복원을 예측하는가 ─────────────────────────────
panels=[(FA,"닫힘유지율","Fashion — 국소 평균 닫힘",LT),
        (FA,"purity",    "Fashion — ball purity",   LT),
        (CI,"purity",    "CIFAR — ball purity",     AC)]
fig,axes=plt.subplots(1,3,figsize=(14.4,4.6))
for ax,(d,k,title,col) in zip(axes,panels):
    r,p=stats.pearsonr(d[k],d.복원); rs,ps=stats.spearmanr(d[k],d.복원)
    ax.scatter(d[k],d.복원,s=64,color=col,alpha=.85,zorder=3)
    for _,row in d.iterrows():
        ax.annotate(row["name"],(row[k],row.복원),textcoords="offset points",
                    xytext=(6,4),fontsize=8.5,color="#555")
    if p<0.05:
        z=np.polyfit(d[k],d.복원,1); xs=np.linspace(d[k].min(),d[k].max(),50)
        ax.plot(xs,np.polyval(z,xs),lw=1.6,ls="--",color=col,alpha=.6,zorder=2)
    ax.set_xlabel(k,fontsize=10.5); ax.set_ylabel("복원 정확도 (%)",fontsize=10.5)
    ax.set_ylim(-6,106)
    verdict="예측한다" if p<0.05 else "예측 못 한다"
    ax.set_title(f"{title}\nr={r:+.2f} (p={p:.3f}) · ρ={rs:+.2f} → {verdict}",fontsize=11)
    bare(ax); ax.grid(alpha=.25,axis="both")
fig.suptitle("클래스별 디코딩 성공을 예측하는 것은 purity 가 아니라 '닫힘'이다",fontsize=13.5,y=1.02)
plt.tight_layout(); plt.savefig(REPORT/"viz_perclass_predictor.png",dpi=150,bbox_inches="tight"); plt.close()

# ── 요약 출력 ──────────────────────────────────────────────────────────────
print("="*72); print("Fashion — 클래스별 복원 (내림차순)"); print("="*72)
print(FA[["name","purity","닫힘유지율","실제","복원"]].round(2).to_string(index=False))
for k in ("닫힘유지율","purity","밀도","r90"):
    r,p=stats.pearsonr(FA[k],FA.복원); print(f"  {k:8s} ↔ 복원  r={r:+.3f} (p={p:.3f})")
print("\n"+"="*72); print("CIFAR — 클래스별 복원 (내림차순)"); print("="*72)
print(CI[["name","purity","실제","복원"]].round(2).to_string(index=False))
r,p=stats.pearsonr(CI.purity,CI.복원); print(f"  purity   ↔ 복원  r={r:+.3f} (p={p:.3f})  → 무관")
print(f"\n저장: {REPORT}/viz_perclass_decode.png, {REPORT}/viz_perclass_predictor.png")
