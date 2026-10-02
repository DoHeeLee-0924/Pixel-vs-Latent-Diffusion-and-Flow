#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""report_*.ipynb 공용 — CSV 를 읽고, 표와 그림을 만든다.

노트북은 얇게 두고 로직은 전부 여기에 둔다. 그래야 report_pca / report_ae /
report_umap / report_final 이 **같은 코드로 같은 그림**을 그린다.
"""
import glob
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.join(os.path.dirname(HERE), "Generate_Model")

mpl.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False,
                     "figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})

DSN = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar": "CIFAR-10"}
DS_ORDER = ["mnist", "fashion", "cifar"]
MC = {"diffusion": "#c44e52", "flow": "#4c72b0"}
# 생성 결과의 space_kind 표기 (evalcnn.space_label 이 넣는 값)
KIND_LABEL = {"pixel": "픽셀", "pca": "패치 PCA", "gpca": "전역 PCA",
              "latent": "AE", "umap": "UMAP"}

# 방법 표기 (2026-09-17 결정). CSV·체크포인트의 원값은 diffusion/flow 그대로 두고
# 사람이 읽는 곳에서만 바꾼다 — 평가를 다시 돌리지 않아도 되고, 원자료가 표기 결정에
# 묶이지 않는다.
#   diffusion = DDPM 계열 확산 (cosine · v-예측 · zero-terminal-SNR), **DDIM 샘플링**
#               워크숍 때의 "DDPM" 도 DDIM 샘플링이었다. 단 그땐 ε-예측이었다
#   flow      = Flow Matching 을 σ_min=0 · 독립 짝짓기 · 균일 t 로 쓴 것 = **Rectified Flow**
METHOD_LABEL = {"diffusion": "Diffusion (DDPM)", "flow": "Rectified Flow (SDE)"}
METHOD_LABEL_DET = {"diffusion": "Diffusion (DDIM)", "flow": "Rectified Flow (Euler)"}

# ── 규약 샘플러 (2026-09-23 확정) ──────────────────────────────────────────
# 확산의 eta=1(DDPM ancestral)이 이론적으로 정해진 끝점이라 이쪽이 기준점이고,
# 흐름은 **그와 같은 노이즈 예산**이 되는 churn 을 계산으로 맞춘다 (match_check.py).
# churn 0.760 은 DDPM 의 **대표 스텝(중앙값)** 주입량과 같은 값이다. 평균(0.613)은
# DDPM 의 마지막 스텝 하나가 1.000 이라 들려 있어 대표값으로 쓰지 않는다.
#
# ⚠ 이 지표(CNN 정확도)는 churn 에 **단조**다 — 0.25<0.5<1.0 순으로 계속 오르고,
#   10,000장 재측정에서도 0.760 이 14/14 로 0.613 을 이겼다. 그러므로 "0.760 이
#   더 좋아서" 고른 것이 **아니다**. 선택 근거는 측정 전에 정해둔 맞춤 기준이고,
#   성능은 근거가 될 수 없다 (되는 조건을 찾아 올라가지 않는다는 이 프로젝트의 규칙).
PROTOCOL = {"diffusion": ("ddpm", None), "flow": ("euler_sde", 0.76)}
DETERMINISTIC = {"diffusion": ("ddim", None), "flow": ("euler", None)}


def mlabel(m):
    return METHOD_LABEL.get(m, m)


KC = {"real": "#555555", "recon": "#2a9d5c", "gen": "#c44e52"}
CLASS_NAMES = {
    "mnist": [str(i) for i in range(10)],
    "fashion": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
    "cifar": ["airplane", "automobile", "bird", "cat", "deer",
              "dog", "frog", "horse", "ship", "truck"],
}


def _select(d, table):
    """(방법 → 샘플러·churn) 표에 맞는 줄만. churn 이 None 이면 샘플러만 본다."""
    keep = pd.Series(False, index=d.index)
    for meth, (samp, churn) in table.items():
        m = (d.method == meth) & (d.sampler == samp)
        if churn is not None:
            m &= np.isclose(d.churn.astype(float), churn, atol=1e-6)
        keep |= m
    return d[keep]


def load(sampler="protocol"):
    """results/cnn_*.csv → 한 DataFrame. 기본은 **규약 샘플러만**.

    `kind=real` 줄은 데이터셋마다 같은 값이 여러 run 에 중복으로 들어 있다
    (run 마다 기준선을 같이 저장하므로). 중복은 표에서만 걷어내고 파일은 그대로 둔다.

    ★ 왜 걸러내는가 (2026-09-23)
    ---------------------------
    조건을 바꿔 다시 잰 값은 **파일명**으로 구분해 따로 남긴다(`_ddpm`,
    `_euler_sde_c0.76`). 그런데 예전에는 파일 **안에** 샘플러를 안 적어서, 여기서
    전부 concat 하면 같은 `run` 에 서로 다른 샘플러의 줄이 2~3개씩 겹쳤다
    (run 28개에 gen 줄 70개). 표·그림이 조용히 섞이던 자리다.

      sampler="protocol"  규약 샘플러만 — 확산 DDPM · 흐름 euler_sde(churn=0.76)
      sampler="det"       옛 결정론 — 확산 DDIM · 흐름 Euler (샘플러 비교용)
      sampler="all"       전부 (run 당 여러 줄. 겹침을 아는 코드에서만 쓸 것)
    """
    fs = sorted(glob.glob(f"{HERE}/results/cnn_*.csv"))
    if not fs:
        raise FileNotFoundError("results/cnn_*.csv 가 없다. 먼저 ./launch_eval.sh 를 돌릴 것")
    d = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in fs], ignore_index=True)
    if "sampler" not in d.columns:
        raise ValueError("CSV 에 sampler 열이 없다. `python backfill_sampler_col.py` 를 먼저 돌릴 것")
    if sampler == "protocol":
        d = _select(d, PROTOCOL)
    elif sampler == "det":
        d = _select(d, DETERMINISTIC)
    elif sampler != "all":
        raise ValueError(f"sampler 는 protocol/det/all 중 하나: {sampler!r}")
    d = d.copy()
    d["dataset"] = pd.Categorical(d.dataset, DS_ORDER, ordered=True)
    # ★ 안전장치 — 한 (run, kind, cls) 가 두 줄이면 다시 섞인 것이다. 조용히 넘기지 않는다.
    if sampler != "all":
        dup = d.duplicated(subset=["run", "kind", "cls"]).sum()
        if dup:
            raise ValueError(f"(run, kind, cls) 가 {dup}줄 겹친다 — 샘플러 구분이 깨졌다")
    return d


def load_both():
    """규약·결정론을 나란히 → 샘플러 비교표용. 한 줄 = 한 (run, kind, cls)."""
    p = load("protocol").assign(설정="확률(규약)")
    q = load("det").assign(설정="결정론(옛)")
    return pd.concat([q, p], ignore_index=True)


def sampler_compare(spaces=None):
    """결정론 샘플러 ↔ 규약(확률) 샘플러. 한 줄 = 한 run.

    천장은 그 run 의 `recon` 줄(pixel 은 `real`)을 쓴다 — 공간 이름으로 다른 표를
    찾아 맞추면 `+KL` 변종에서 어긋난다."""
    out = []
    for mode, col in [("det", "결정론"), ("protocol", "확률")]:
        o = overall(load(mode))
        g = o[o.kind == "gen"].set_index("run")
        cl = (o[o.kind == "recon"].set_index("run").acc
              .combine_first(g.index.to_series().map(
                  lambda r: o[(o.kind == "real") & (o.run == r)].acc.iloc[0])))
        t = pd.DataFrame(dict(dataset=g.dataset, space=g.space, space_kind=g.space_kind,
                              method=g.method, budget=g.index.map(budget_of),
                              sampler=g.sampler, churn=g.churn,
                              acc=g.acc * 100, unknown=g.unknown * 100, 천장=cl * 100))
        out.append(t.add_suffix(f"_{col}") if col == "확률" else t)
    a, b = out
    t = a.join(b[[f"acc_확률", f"unknown_확률", f"sampler_확률", f"churn_확률"]])
    t = t.rename(columns={"acc": "결정론", "unknown": "unknown_결정론",
                          "acc_확률": "확률", "unknown_확률": "unknown_확률"})
    t["이득"] = t["확률"] - t["결정론"]
    t["남은여유"] = t["천장"] - t["결정론"]
    t["회복률"] = np.where(t["남은여유"] > 0.05, t["이득"] / t["남은여유"] * 100, np.nan)
    if spaces:
        t = t[t.space_kind.isin(spaces)]
    return order_runs(t.reset_index()).reset_index(drop=True)


def rq2_gap(spaces=None):
    """RQ2 — 같은 (데이터셋·공간·예산)에서 Diffusion 과 Flow 의 차이.
    결정론일 때와 규약(확률)일 때를 나란히 본다."""
    rows = []
    for mode, col in [("det", "결정론"), ("protocol", "확률(규약)")]:
        o = overall(load(mode))
        g = o[o.kind == "gen"].copy()
        g["budget"] = g.run.map(budget_of)
        for k, sub in g.groupby(["dataset", "space", "budget"], observed=True):
            if sub.method.nunique() != 2:
                continue
            d = sub[sub.method == "diffusion"].acc.iloc[0] * 100
            f = sub[sub.method == "flow"].acc.iloc[0] * 100
            rows.append(dict(dataset=k[0], space=k[1], budget=k[2], 설정=col,
                             diffusion=round(d, 2), flow=round(f, 2), 차이=round(d - f, 2)))
    t = pd.DataFrame(rows)
    return t.pivot_table(index=["dataset", "space", "budget"], columns="설정",
                         values="차이", observed=True).reset_index()


BUDGET_STEP, BUDGET_TIME = "같은 step", "같은 시간"


def budget_of(run):
    """`_tm_` 이 붙은 run 은 픽셀과 **같은 벽시계 시간**을 주고 학습한 것이다 (CIFAR 만).
    나머지는 픽셀과 **같은 step**. 두 예산을 한 표에서 섞어 최고값을 고르면 안 된다."""
    return BUDGET_TIME if "_tm_" in str(run) else BUDGET_STEP


def order_runs(df):
    """표·그림 공통 정렬: 데이터셋 → **같은 step 먼저** → **pixel(기준선) 먼저** → 공간 → 방법.
    한글 문자열 정렬에 맡기면 '같은 시간' 이 '같은 step' 보다 앞에 오고 pixel 이 맨 뒤로 간다."""
    df = df.copy()
    b = df["budget"] if "budget" in df else df.run.map(budget_of)
    df["_b"] = b.map({BUDGET_STEP: 0, BUDGET_TIME: 1})
    df["_p"] = (df.space != "pixel").astype(int)
    keys = (["dataset"] if "dataset" in df else []) + ["_b", "_p", "space", "method"]
    return df.sort_values(keys).drop(columns=["_b", "_p"])


def overall(d):
    """cls=ALL 만. 한 줄 = 한 (run, kind)."""
    return d[d.cls.astype(str) == "ALL"].copy()


def per_class(d):
    o = d[d.cls.astype(str) != "ALL"].copy()
    o["cls"] = o.cls.astype(int)
    return o


def baseline_rows(d):
    """데이터셋별 real 한 줄씩 (중복 제거)."""
    r = overall(d)
    r = r[r.kind == "real"].drop_duplicates(subset=["dataset"])
    return r.set_index("dataset")


def summary_table(d, spaces=None):
    """표현공간 × 방법 요약. gen 줄에 그 공간의 recon(천장)과 real(바닥)을 붙인다."""
    o = overall(d)
    if spaces:
        o = o[o.space_kind.isin(spaces) | (o.kind == "real")]
    gen = o[o.kind == "gen"].copy()
    rec = o[o.kind == "recon"].set_index("run")
    real = baseline_rows(d)
    gen["천장(recon)"] = [rec.acc.get(r, np.nan) for r in gen.run]
    gen["실제(real)"] = [real.acc.get(ds, np.nan) for ds in gen.dataset]
    gen["천장대비"] = gen.acc - gen["천장(recon)"]
    gen["budget"] = gen.run.map(budget_of)
    # 픽셀 대비는 **같은 데이터셋 · 같은 방법**의 픽셀 줄과 뺀다. 픽셀은 100k step 한
    # 종류뿐이고, 시간맞춤(tm) run 은 그 픽셀의 학습 시간에 맞춘 것이라 같은 줄이 기준이다.
    pix = (overall(d).query("kind == 'gen' and space_kind == 'pixel'")
           .set_index(["dataset", "method"]).acc)
    gen["픽셀대비"] = [r.acc - pix.get((r.dataset, r.method), np.nan)
                    for _, r in gen.iterrows()]
    cols = ["dataset", "space", "method", "budget", "compression", "step", "train_h",
            "acc", "unknown", "acc_known", "천장(recon)", "실제(real)", "천장대비",
            "픽셀대비", "sec_per_1000"]
    out = order_runs(gen[cols + ["run"]]).drop(columns="run").reset_index(drop=True)
    return out


def fmt(t):
    """표를 %로 보기 좋게."""
    pc = ["acc", "unknown", "acc_known", "천장(recon)", "실제(real)", "천장대비", "픽셀대비"]
    s = t.copy()
    for c in pc:
        if c in s:
            s[c] = (s[c] * 100).round(2)
    if "method" in s:
        s["method"] = s["method"].map(mlabel)
    s = s.rename(columns={"dataset": "데이터셋", "space": "표현공간", "method": "방법",
                          "compression": "압축", "step": "step", "train_h": "학습h",
                          "acc": "정확도%", "unknown": "unknown%", "acc_known": "known정확도%",
                          "천장(recon)": "천장%", "실제(real)": "실제%", "천장대비": "천장대비%p",
                          "픽셀대비": "픽셀대비%p", "budget": "예산",
                          "sec_per_1000": "생성s/1k"})
    return s


# ── 그림 ──────────────────────────────────────────────────────────────────
def _gen_rows(o, budget=None):
    g = o[o.kind == "gen"].copy()
    g["budget"] = g.run.map(budget_of)
    if budget:
        g = g[g.budget == budget]
    return order_runs(g)


def _run_label(r):
    return (f"{r.space} · {mlabel(r.method)}"
            + (" · 같은 시간" if budget_of(r.run) == BUDGET_TIME else ""))


def plot_overall(d, spaces=None, title=""):
    """데이터셋별 가로 점그림 — 생성 정확도(점) · 그 공간의 천장(초록 세로선) · 실제(점선).

    막대 대신 점을 쓰는 이유: 정확도가 90%대에 몰려 있어 0 에서 시작하는 막대로는 0.3%p
    차이가 안 보인다. 점그림은 축을 데이터 범위로 좁혀도 길이를 오독할 일이 없다."""
    from matplotlib.lines import Line2D
    o = overall(d)
    if spaces:
        o = o[o.space_kind.isin(spaces) | (o.kind == "real")]
    dss = [x for x in DS_ORDER if ((o.dataset == x) & (o.kind == "gen")).any()]
    if not dss:
        print("(결과 없음)"); return
    ns = [len(_gen_rows(o[o.dataset == ds])) for ds in dss]
    fig, axes = plt.subplots(len(dss), 1, figsize=(9.5, 0.36 * sum(ns) + 1.3 * len(dss)),
                             gridspec_kw=dict(height_ratios=[n + 1.5 for n in ns]),
                             squeeze=False)
    for ax, ds in zip(axes[:, 0], dss):
        s = o[o.dataset == ds]
        real = s[s.kind == "real"].acc.iloc[0]
        g = _gen_rows(s)
        rec = s[s.kind == "recon"].set_index("run").acc
        y = np.arange(len(g))
        vals = list(g.acc) + [rec.get(r, np.nan) for r in g.run] + [real]
        lo = np.floor((np.nanmin(vals) * 100 - 3) / 5) * 5
        for i, (_, r) in enumerate(g.iterrows()):
            c = rec.get(r.run, np.nan)
            if not np.isnan(c):
                ax.plot([r.acc * 100, c * 100], [i, i], color="#bbbbbb", lw=2, zorder=2)
                ax.plot([c * 100], [i], marker="|", ms=16, mew=2.5, color=KC["recon"], zorder=3)
            ax.plot([r.acc * 100], [i], "o", ms=8, color=MC.get(r.method, "#888"), zorder=4)
            ax.text(100.6, i, f"{r.acc*100:.2f}%", va="center", fontsize=8.5)
        ax.axvline(real * 100, color=KC["real"], ls="--", lw=1.3, zorder=1)
        ax.set_yticks(y); ax.set_yticklabels([_run_label(r) for _, r in g.iterrows()], fontsize=8.5)
        ax.invert_yaxis(); ax.set_xlim(lo, 100.5)
        ax.set_title(f"{DSN[ds]}  (실제 데이터 {real*100:.2f}%)", loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0)
    axes[-1, 0].set_xlabel("정확도 (%)")
    hs = [Line2D([], [], marker="o", ls="", color=MC[m], label=mlabel(m)) for m in MC] + [
        Line2D([], [], marker="|", ls="", ms=12, mew=2.5, color=KC["recon"], label="그 공간의 복원 천장"),
        Line2D([], [], ls="--", color=KC["real"], label="실제 데이터")]
    fig.legend(handles=hs, loc="upper center", ncol=4, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title or "생성 이미지 정확도", y=1.04)
    fig.tight_layout(); plt.show()


def plot_loss_decomposition(d, spaces=None):
    """실제 대비 잃은 정확도를 두 몫으로 나눈다.

        실제 − 생성 = (실제 − 천장)   +   (천장 − 생성)
                      표현공간이 잃은 몫   생성모델이 잃은 몫

    픽셀은 표현공간 손실이 0 이다(복원이 항등). 이 그림 한 장으로 '떨어진 게 표현공간
    탓인가 생성 탓인가' 가 갈린다. 생성 몫이 **음수**면 천장을 넘은 것 — 지표가 깨진 신호."""
    t = summary_table(d, spaces)
    if t.empty:
        print("(결과 없음)"); return
    t = order_runs(t)
    t["rep"] = np.where(t["천장(recon)"].isna(), 0.0, t["실제(real)"] - t["천장(recon)"]) * 100
    t["gen"] = np.where(t["천장(recon)"].isna(), t["실제(real)"] - t.acc,
                        t["천장(recon)"] - t.acc) * 100
    dss = [x for x in DS_ORDER if (t.dataset == x).any()]
    ns = [(t.dataset == ds).sum() for ds in dss]
    fig, axes = plt.subplots(len(dss), 1, figsize=(9.5, 0.36 * sum(ns) + 1.3 * len(dss)),
                             gridspec_kw=dict(height_ratios=[n + 1.5 for n in ns]),
                             squeeze=False)
    xmax = (t.rep.clip(lower=0) + t.gen.clip(lower=0)).max() * 1.18 + 0.5
    for ax, ds in zip(axes[:, 0], dss):
        s = t[t.dataset == ds].reset_index(drop=True)
        y = np.arange(len(s))
        ax.barh(y, s.rep, color="#8fbfa3", label="표현공간이 잃은 몫 (실제 − 천장)", zorder=3)
        ax.barh(y, s.gen, left=s.rep.clip(lower=0), color="#d98a8c",
                label="생성모델이 잃은 몫 (천장 − 생성)", zorder=3)
        for i, r in s.iterrows():
            tot = r.rep + r.gen
            ax.text(max(r.rep, 0) + max(r.gen, 0) + 0.15, i, f"−{tot:.2f}%p", va="center", fontsize=8.5)
            if r.gen < -0.5:
                ax.text(0.1, i, "⚠ 천장 초과", va="center", fontsize=8, color="crimson")
        ax.set_yticks(y); ax.set_yticklabels(
            [f"{r.space} · {mlabel(r.method)}" + (" · 같은 시간" if r.budget == BUDGET_TIME else "")
             for _, r in s.iterrows()], fontsize=8.5)
        ax.invert_yaxis(); ax.set_xlim(min(0, s.gen.min() - 0.5), xmax)
        ax.set_title(DSN[ds], loc="left", fontsize=11); ax.grid(axis="y", alpha=0)
    axes[-1, 0].set_xlabel("실제 데이터 대비 잃은 정확도 (%p)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("떨어진 정확도는 어디서 잃었나", y=1.04)
    fig.tight_layout(); plt.show()


def plot_per_class(d, dataset, spaces=None, metric="acc", budget=BUDGET_STEP):
    """클래스별 막대 — 워크숍 발표의 그 그림. 막대는 0 에서 시작한다(길이가 값이다).

    series 가 많으면 읽을 수 없어서 기본은 **같은 step 예산만** 그린다.
    모든 run 을 한눈에 보려면 plot_per_class_heatmap 을 쓴다."""
    o = per_class(d)
    o = o[o.dataset == dataset]
    if spaces:
        o = o[o.space_kind.isin(spaces) | (o.kind == "real")]
    g = o[o.kind == "gen"]
    if budget:
        g = g[g.run.map(budget_of) == budget]
    if g.empty:
        print(f"({DSN[dataset]}: 해당 결과 없음)"); return
    order = order_runs(g.drop_duplicates("run")).run.tolist()
    names = CLASS_NAMES[dataset]
    fig, ax = plt.subplots(figsize=(12, 4.0))
    w = 0.8 / len(order)
    for i, r in enumerate(order):
        s = g[g.run == r].sort_values("cls")
        ax.bar(np.arange(10) + i * w - 0.4 + w / 2, s[metric] * 100, w,
               label=_run_label(s.iloc[0]), zorder=3)
    real = o[o.kind == "real"].drop_duplicates("cls").sort_values("cls")
    if not real.empty:
        ax.plot(np.arange(10), real[metric] * 100, "k--o", ms=3, lw=1.2, label="실제 데이터", zorder=5)
    ax.set_xticks(range(10)); ax.set_xticklabels(names, rotation=20, fontsize=8.5)
    ax.set_ylabel(("정확도" if metric == "acc" else "unknown") + " (%)")
    ax.set_title(f"{DSN[dataset]} — 클래스별 " + ("정확도" if metric == "acc" else "unknown 비율")
                 + (f"  ({budget})" if budget else ""), loc="left")
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    if metric == "acc":
        ax.set_ylim(0, 102)
    fig.tight_layout(); plt.show()


def plot_per_class_heatmap(d, dataset, spaces=None, metric="acc"):
    """클래스별 히트맵 — run 이 많아도 읽힌다. 칸마다 값을 적는다.

    맨 위에 실제 데이터, 표현공간마다 천장(recon) 줄을 생성 줄 바로 위에 둔다."""
    o = per_class(d)
    o = o[o.dataset == dataset]
    if spaces:
        o = o[o.space_kind.isin(spaces) | (o.kind == "real")]
    if (o.kind == "gen").sum() == 0:
        print(f"({DSN[dataset]}: 해당 결과 없음)"); return
    rows, labels = [], []
    real = o[o.kind == "real"].drop_duplicates("cls").sort_values("cls")
    rows.append(real[metric].values * 100); labels.append("실제 데이터")
    gen = o[o.kind == "gen"].copy(); gen["budget"] = gen.run.map(budget_of)
    for sp in sorted(gen.space.unique(), key=lambda x: (x != "pixel", x)):
        rec = o[(o.kind == "recon") & (o.space == sp)].drop_duplicates("cls").sort_values("cls")
        if not rec.empty:
            rows.append(rec[metric].values * 100); labels.append(f"  천장 · {sp}")
        gs = order_runs(gen[gen.space == sp].drop_duplicates("run"))
        for r in gs.run:
            s = gen[gen.run == r].sort_values("cls")
            rows.append(s[metric].values * 100); labels.append(_run_label(s.iloc[0]))
    M = np.vstack(rows)
    fig, ax = plt.subplots(figsize=(11.5, 0.42 * len(rows) + 1.4))
    if metric == "acc":
        vmin = max(0, np.floor(np.nanmin(M) / 10) * 10); cmap, vmax = "RdYlGn", 100
    else:
        vmin, vmax, cmap = 0, max(20, np.ceil(np.nanmax(M) / 5) * 5), "Reds"
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            dark = (v - vmin) / (vmax - vmin) < 0.25 if metric == "acc" else (v - vmin) / (vmax - vmin) > 0.6
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.8,
                    color="white" if dark else "black")
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASS_NAMES[dataset], rotation=20, fontsize=8.5)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
    ax.grid(False)
    ax.set_title(f"{DSN[dataset]} — 클래스별 " + ("정확도 (%)" if metric == "acc" else "unknown (%)"),
                 loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.tight_layout(); plt.show()


def verdict(d, spaces, name):
    """판정 문장을 표에서 직접 만든다 — 손으로 쓴 결론과 표가 어긋나지 않게.

    ★ '최고값' 을 고르지 않는다. 변종이 여럿이면 **전부** 나열한다. 최고값만 뽑으면
      조건을 바꿔가며 되는 줄을 찾아오는 것과 같아진다.
    ★ 같은 step 과 같은 시간(tm)을 **섞지 않는다.** 줄마다 예산을 적는다.
    ★ 픽셀 대비는 같은 데이터셋 · 같은 방법의 픽셀 줄과 뺀다 (spaces 로 걸러도 유지)."""
    sel = summary_table(d, spaces)
    if sel.empty:
        display(Markdown(f"**{name}: 결과 없음**")); return
    lines = [f"### {name} — 데이터가 말하는 것\n"]
    for ds in DS_ORDER:
        s_ = sel[sel.dataset == ds]
        if s_.empty:
            continue
        real = s_["실제(real)"].iloc[0]
        lines.append(f"**{DSN[ds]}** (실제 데이터 {real*100:.2f}%)\n")
        for _, r in s_.sort_values(["budget", "space", "method"]).iterrows():
            head = f"- {r.space} · {mlabel(r.method)} · {r.budget}({int(r.step/1000)}k step, {r.train_h:.1f}h): "
            body = f"**{r.acc*100:.2f}%**, unknown {r.unknown*100:.1f}%"
            if not np.isnan(r["천장(recon)"]):
                body += f" · 천장 {r['천장(recon)']*100:.2f}% (천장대비 {r['천장대비']*100:+.2f}%p)"
            if r.space != "pixel" and not np.isnan(r["픽셀대비"]):
                body += f" · **픽셀대비 {r['픽셀대비']*100:+.2f}%p**"
            lines.append(head + body)
            if not np.isnan(r["천장대비"]) and r["천장대비"] > 0.01:
                lines.append(f"  - ⚠ 천장을 {r['천장대비']*100:.1f}%p 넘었다 — 품질이 아니라 "
                             "전형성을 재고 있다는 신호. 이 줄로 우열을 매기지 말 것")
        lines.append("")
    display(Markdown("\n".join(lines)))


def show_grids(pattern, n=4, width=330):
    """샘플 그리드 PNG 를 나란히."""
    from IPython.display import HTML
    fs = sorted(glob.glob(f"{HERE}/figures/{pattern}"))[:n]
    if not fs:
        print(f"(그리드 없음: {pattern})"); return
    h = "".join(f'<figure style="display:inline-block;margin:4px;text-align:center">'
                f'<img src="figures/{os.path.basename(f)}" width="{width}">'
                f'<figcaption style="font-size:11px">{os.path.basename(f)[:-4]}</figcaption>'
                f'</figure>' for f in fs)
    display(HTML(h))


# ── 표현공간 자체의 측정 (생성 전) ─────────────────────────────────────────
# cnn_*.csv 가 "생성까지 간 결과" 라면, 아래 셋은 **확산을 돌리기 전에** 잴 수 있는
# 것들이다. 후보를 거르는 데 쓰라고 따로 둔다.
# ★ 이름 정정 (2026-09-22). 예전엔 이걸 "σ-천장" 이라 불렀는데 **천장이 아니다.**
#   실측: σ=0.3 은 9개 공간 **전부**에서 실제 생성 정확도보다 낮다(평균 −11.1%p).
#   σ=0.2 도 3/9 만 위에 있다. 상한 역할을 하는 것은 **σ=0 뿐**이다(8/9, +3.7%p).
#   따라서 σ>0 은 '천장' 이 아니라 **노이즈 내성**(강건도) 이다 — 수준이 아니라
#   **순위**를 읽는 값이다. CSV 열 이름(ceil_s*)은 기존 파일 호환을 위해 두고,
#   불러올 때 rob_s* 로 바꾼다.
SIGMA_COLS = ["rob_s0.1", "rob_s0.2", "rob_s0.3"]
_CEIL2ROB = {"ceil_s0.1": "rob_s0.1", "ceil_s0.2": "rob_s0.2", "ceil_s0.3": "rob_s0.3"}


def load_ceilings():
    """results/ceilings_test.csv — 표현공간 × 압축비 × σ 천장. **테스트셋 기준**."""
    p = f"{HERE}/results/ceilings_test.csv"
    if not os.path.exists(p):
        raise FileNotFoundError("ceilings_test.csv 없음 — python ceilings.py 를 먼저 돌릴 것")
    d = pd.read_csv(p, encoding="utf-8-sig").rename(columns=_CEIL2ROB)
    d["dataset"] = pd.Categorical(d.dataset, DS_ORDER, ordered=True)
    return d


def load_sigma_validation():
    """results/sigma_validation.csv — σ 천장이 생성 순위를 맞히는가."""
    p = f"{HERE}/results/sigma_validation.csv"
    if not os.path.exists(p):
        raise FileNotFoundError("sigma_validation.csv 없음 — python sigma_validate.py")
    d = pd.read_csv(p, encoding="utf-8-sig")
    d["dataset"] = pd.Categorical(d.dataset, DS_ORDER, ordered=True)
    return d


def load_decoder_diag():
    p = f"{HERE}/results/decoder_diag.csv"
    if not os.path.exists(p):
        raise FileNotFoundError("decoder_diag.csv 없음 — python decoder_diag.py")
    return pd.read_csv(p, encoding="utf-8-sig")


def plot_compression_curve(d=None):
    """압축비 ↔ 천장. 방식별로 선을 나눈다. x 는 로그(압축비)."""
    d = load_ceilings() if d is None else d
    d = d[(d.epochs.isin([0, 30])) & (d.width.isin([0, 128]))]
    dss = [x for x in DS_ORDER if (d.dataset == x).any()]
    fig, axes = plt.subplots(1, len(dss), figsize=(4.8 * len(dss), 4.0), squeeze=False)
    style = {"ae": ("AE", "o-", "#c44e52"), "pca_patch": ("패치 PCA", "s--", "#8a8a86"),
             "pca_global": ("전역 PCA", "^-", "#4c72b0"), "umap": ("UMAP", "v:", "#2a9d5c")}
    for ax, ds in zip(axes[0], dss):
        s = d[d.dataset == ds]
        real = s[s.kind == "real"].ceiling.iloc[0]
        for k, (lab, mk, col) in style.items():
            t = s[s.kind == k].sort_values("compression")
            if t.empty:
                continue
            ax.plot(t.compression, t.ceiling, mk, color=col, label=lab, ms=5)
        ax.axhline(real, color=KC["real"], ls="--", lw=1.2)
        ax.set_xscale("log", base=2); ax.set_xlabel("압축비 (배, 로그)")
        ax.set_ylabel("복원 천장 (%)"); ax.set_ylim(0, 102)
        ax.set_title(f"{DSN[ds]}  (실제 {real:.1f}%)", loc="left", fontsize=11)
        ax.legend(fontsize=8)
    # MNIST·Fashion 은 AE·PCA 체크포인트가 8배 하나뿐이라 점이 하나씩이다.
    # 곡선(=추세)은 CIFAR 에서만 볼 수 있다. 제목이 그보다 많이 주장하면 안 된다.
    fig.suptitle("압축비 ↔ 복원 천장  (곡선은 CIFAR 만 — 나머지는 8배 한 지점씩)", y=1.02)
    fig.tight_layout(); plt.show()


def plot_sigma_ceiling(d=None, dataset=None):
    """σ(잠재 오차) ↔ 천장. 선이 가파를수록 그 공간은 생성 오차에 취약하다."""
    d = load_ceilings() if d is None else d
    d = d[(d.epochs.isin([0, 30])) & (d.width.isin([0, 128])) & (d.kind != "real")]
    if dataset:
        d = d[d.dataset == dataset]
    dss = [x for x in DS_ORDER if (d.dataset == x).any()]
    sig = [0.0] + [float(c.split("_s")[1]) for c in SIGMA_COLS]
    # CIFAR 은 공간이 15종이라 범례를 안에 두면 그림 절반을 가린다.
    # 데이터셋별로 한 줄씩 쌓고 범례는 **밖으로** 뺀다 (2026-09-22).
    fig, axes = plt.subplots(len(dss), 1, figsize=(7.2, 3.6 * len(dss)), squeeze=False)
    for ax, ds in zip(axes[:, 0], dss):
        s = d[d.dataset == ds].sort_values(["compression", "space"])
        for _, r in s.iterrows():
            ax.plot(sig, [r.ceiling] + [r[c] for c in SIGMA_COLS], "o-", ms=4,
                    label=f"{r.space} ({r.compression:g}배)")
        ax.set_xlabel("잠재에 준 노이즈 σ (잠재 std=1)")
        ax.set_ylabel("정확도 (%)"); ax.set_ylim(0, 102)
        ax.set_title(DSN[ds], loc="left", fontsize=11)
        ax.legend(fontsize=7, ncol=1, bbox_to_anchor=(1.01, 1), loc="upper left",
                  frameon=False)
    fig.suptitle("노이즈 내성 — 잠재가 어긋났을 때 얼마나 버티나 "
                 "(σ=0 만 상한이고, σ>0 은 순위를 보는 값)", y=1.02)
    fig.tight_layout(); plt.show()


def plot_sigma_validation(d=None):
    """σ 천장 vs 실제 생성 정확도. 대각선에 가까울수록 좋은 예측이다."""
    d = load_sigma_validation() if d is None else d
    cols = [c for c in d.columns if c.startswith("s") and c[1:].replace(".", "").isdigit()]
    # ★ 열 이름은 f"s{σ:g}" 라 σ=0 은 "s0" 이다 ("s0.0" 아님 — 그렇게 찾다가
    #   비교 기준 패널이 통째로 빠졌다, 2026-09-22)
    show = [c for c in ["s0", "s0.2", "s0.3"] if c in cols]
    assert show, f"σ 열을 못 찾았다: {cols}"
    fig, axes = plt.subplots(1, len(show), figsize=(4.3 * len(show), 4.1), squeeze=False)
    for ax, c in zip(axes[0], show):
        for ds in DS_ORDER:
            s = d[d.dataset == ds]
            if s.empty:
                continue
            ax.scatter(s[c], s.gen, s=55, label=DSN[ds], zorder=3)
        lo = min(d[c].min(), d.gen.min()) - 4
        ax.plot([lo, 100], [lo, 100], "k--", lw=1, label="완벽한 예측")
        ax.set_xlim(lo, 101); ax.set_ylim(lo, 101)
        ax.set_xlabel(("σ=0 복원 천장" if c == "s0" else f"σ={c[1:]} 노이즈 내성") + " (%)")
        ax.set_ylabel("실제 생성 정확도 (%)")
        lab = "σ=0 — 복원 천장(진짜 상한)" if c == "s0" else f"σ = {c[1:]} — 노이즈 내성"
        ax.set_title(lab, loc="left", fontsize=11); ax.legend(fontsize=7.5)
    fig.suptitle("σ=0 은 상한이라 점이 대각선 아래에 있고, σ 를 키우면 대각선을 "
                 "지나쳐 **아래로 내려간다** — 수준이 아니라 순위를 볼 것", y=1.02)
    fig.tight_layout(); plt.show()


def screening_check(sv=None, budget=None):
    """"돌리기 전에 고를 수 있었나" — 선별 기준으로 골랐을 때 **얼마나 손해 보나**.

    ★ **공간 단위로 본다.** σ-천장은 공간의 성질이라 Diffusion 과 RF 를 원리상 구분하지
      못한다. `공간×방법` 단위로 1위 적중을 세면 셀 수 없는 것을 세는 것이다
      (실제로 CIFAR 의 '오답' 은 공간은 맞히고 방법만 틀린 0.40%p 차이였다).
    ★ **적중/오답 대신 손해(regret)** 를 쓴다. 후보가 0.08%p 차이로 갈릴 때 "틀렸다" 는
      의미가 없다. 그 기준으로 골랐을 때 **실제로 몇 %p 를 잃는가** 가 답해야 할 질문이다.
    ★ 예산을 섞지 않는다. 기본은 '같은 step' 만 본다.
    """
    sv = load_sigma_validation() if sv is None else sv
    if "budget" in sv:
        sv = sv[sv.budget == (budget or BUDGET_STEP)]
    crit = [c for c in ["s0", "s0.1", "s0.2", "s0.3"] if c in sv.columns]
    # 공간 단위로 접는다 — 방법은 평균낸다 (기준이 구분하지 못하므로)
    agg = {c: "mean" for c in crit}; agg["gen"] = "mean"
    sp = sv.groupby(["dataset", "space"], observed=True).agg(agg).reset_index()
    rows = []
    for ds, g in sp.groupby("dataset", observed=True):
        if len(g) < 2:
            continue
        best = g.loc[g.gen.idxmax()]
        r = dict(데이터셋=DSN[ds], 후보공간=len(g), 실제최고=best.space,
                 실제정확도=round(best.gen, 2))
        for c in crit:
            pick = g.loc[g[c].idxmax()]
            r[f"σ={c[1:] or '0'} 선택"] = pick.space
            r[f"σ={c[1:] or '0'} 손해"] = round(best.gen - pick.gen, 2)
        rows.append(r)
    t = pd.DataFrame(rows)
    display(t)
    msg = ["**기준별 평균 손해** (그 기준으로 골랐을 때 최고 대비 잃는 정확도)\n"]
    for c in crit:
        col = f"σ={c[1:] or '0'} 손해"
        msg.append(f"- σ={c[1:] or '0'} → **{t[col].mean():.2f}%p** "
                   f"(최악 {t[col].max():.2f}%p)")
    msg.append("\n손해가 0 이면 그 기준만으로 최적 공간을 고를 수 있었다는 뜻이다.")
    display(Markdown("\n".join(msg)))
    return t
