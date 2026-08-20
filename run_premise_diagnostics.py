#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""(나) 전제 진단 — '중심+반경' 방식이 어느 데이터에서 죽는가를 지표로 만든다.

왜 이걸 하는가
--------------
MNIST 에서 반경 제약(사후 truncation / 코어 학습 / center guidance)이 잘 듣는 이유는
UMAP-2D 좌표에서 **'중심거리'와 '클래스 소속'이 거의 같은 변수**이기 때문이다.
실측: 실제 학습 latent 를 거리 구간별로 디코딩·분류하면

    d/r90    0~0.25   0.25~0.5   0.5~0.75   0.75~1.0   1.0~1.5   1.5~
    정확도    99.8%     95.5%      88.4%      79.9%     49.7%    0.6%

낙차 99.1%p. 이게 전제다. 복잡한 데이터에서 이 낙차가 사라지면 방법도 같이 죽는다.

CIFAR-10 으로 바로 뛰면 실패해도 **왜** 실패했는지 모른다. 그래서 먼저
전제 자체를 재는 지표를 정의하고, 데이터셋을 난이도 순으로 늘어놓는다.

진단 지표 (전부 디코더·분류기·생성모델 불필요 — 잠재 좌표와 라벨만 있으면 된다)
    ball_purity  : 클래스 c 의 반경 r_q 공 안에 있는 점 중 실제로 c 인 비율
                   ★ 가장 중요. 1 에 가까워야 '반경 제약 = 클래스 제약' 이 성립한다.
                   MNIST 에서 이게 높기 때문에 truncation 이 100% 를 냈던 것이다.
    concentration: 중심 근처(0.25·r90) 밀도 / 2D 균등 기대치(6.25%)
                   1.0 이면 중심이 아무 특별한 지점이 아니다 → '코어' 개념이 무의미
    dom_weight   : GMM 2성분 중 큰 쪽 가중치. 낮으면 다봉 → 중심 하나로 요약 불가
    silhouette   : 클래스가 애초에 분리되는가
    core_kept    : 코어 절단 시 남는 분산 비율 (버리는 정보량)

  python3 run_premise_diagnostics.py
  DATASETS=mnist,fashion N_SUB=10000 python3 run_premise_diagnostics.py
"""
import os
import time

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import umap
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from torchvision import datasets, transforms

ROOT = "/home/ldh3122/SCLAB_2026FW"
RESULT, REPORT, DATA = f"{ROOT}/experiment_results", f"{ROOT}/report_outputs", f"{ROOT}/data"
os.makedirs(REPORT, exist_ok=True)
OUT = os.environ.get("OUT_CSV", f"{RESULT}/premise_diagnostics.csv")
CACHE = f"{ROOT}/eval_cache/premise_umap"
os.makedirs(CACHE, exist_ok=True)

N_SUB = int(os.environ.get("N_SUB", 20000))
Q_LIST = [0.1, 0.3, 0.5, 0.9]
DATASETS = os.environ.get("DATASETS", "mnist,fashion,cifar10").split(",")

_av = {f.name for f in fm.fontManager.ttflist}
for _c in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if _c in _av:
        plt.rcParams["font.family"] = _c
        plt.rcParams["axes.unicode_minus"] = False
        break


def log(m):
    print(m, flush=True)


# ------------------------------ 데이터 ------------------------------
def load_raw(name):
    """원본 픽셀을 평탄화해서 반환. MNIST 파이프라인과 같은 조건으로 맞춘다
    (별도 특징추출 없이 raw pixel → UMAP).

    이름에 '_feat' 를 붙이면 ImageNet 사전학습 ResNet-18 특징(512-d)을 쓴다.
    'raw pixel 로는 안 된다'와 'UMAP 으로는 안 된다'는 전혀 다른 주장이라
    둘을 구분하려면 이 대조가 반드시 필요하다.
    """
    if name.endswith("_feat"):
        return load_feat(name[:-5])
    tf = transforms.ToTensor()
    if name == "mnist":
        ds = datasets.MNIST(DATA, train=True, download=True, transform=tf)
    elif name == "fashion":
        ds = datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
    elif name == "cifar10":
        ds = datasets.CIFAR10(DATA, train=True, download=True, transform=tf)
    else:
        raise ValueError(name)
    X = ds.data
    y = np.array(ds.targets)
    X = X.numpy() if hasattr(X, "numpy") else np.asarray(X)
    X = X.reshape(len(X), -1).astype(np.float32) / 255.0
    return X, y


def load_feat(base):
    """ImageNet 사전학습 ResNet-18 의 penultimate 특징(512-d)."""
    import torch
    from torchvision.models import ResNet18_Weights, resnet18
    f = f"{CACHE}/{base}_feat.npy"
    fy = f"{CACHE}/{base}_feat_y.npy"
    if os.path.exists(f):
        return np.load(f), np.load(fy)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = ResNet18_Weights.IMAGENET1K_V1
    net = resnet18(weights=w).to(dev).eval()
    net.fc = torch.nn.Identity()
    pre = w.transforms()                       # resize 224 + ImageNet 정규화
    if base == "cifar10":
        ds = datasets.CIFAR10(DATA, train=True, download=True, transform=pre)
    elif base == "fashion":
        ds = datasets.FashionMNIST(DATA, train=True, download=True,
                                   transform=transforms.Compose(
                                       [transforms.Grayscale(3), pre]))
    elif base == "mnist":
        ds = datasets.MNIST(DATA, train=True, download=True,
                            transform=transforms.Compose(
                                [transforms.Grayscale(3), pre]))
    else:
        raise ValueError(base)

    from torch.utils.data import DataLoader
    # num_workers>0 은 이 환경의 forkserver 에서 ConnectionResetError 로 죽는다
    dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    outs, ys = [], []
    log(f"  [{base}_feat] ResNet-18 특징 추출 ...")
    t0 = time.time()
    with torch.no_grad():
        for xb, yb in dl:
            outs.append(net(xb.to(dev, non_blocking=True)).cpu().numpy())
            ys.append(yb.numpy())
    X = np.concatenate(outs).astype(np.float32)
    y = np.concatenate(ys)
    log(f"  [{base}_feat] 완료 {time.time()-t0:.0f}s  X={X.shape}")
    np.save(f, X); np.save(fy, y)
    return X, y


def get_latent(name):
    """UMAP-2D 좌표. 프로젝트와 동일한 하이퍼파라미터를 쓴다."""
    fz, fy = f"{CACHE}/{name}_Z_{N_SUB}.npy", f"{CACHE}/{name}_y_{N_SUB}.npy"
    if os.path.exists(fz):
        return np.load(fz), np.load(fy)
    X, y = load_raw(name)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), min(N_SUB, len(X)), replace=False)
    X, y = X[idx], y[idx]
    log(f"  [{name}] UMAP fit  X={X.shape} ...")
    t0 = time.time()
    Z = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                  metric="euclidean", random_state=42).fit_transform(X)
    log(f"  [{name}] UMAP 완료 {time.time()-t0:.0f}s")
    np.save(fz, Z); np.save(fy, y)
    return Z, y


# ------------------------------ 진단 ------------------------------
def diagnose(Z, y, name):
    """whitened 좌표에서 계산한다 (MNIST 파이프라인과 동일 규약)."""
    mu, sd = Z.mean(0, keepdims=True), Z.std(0, keepdims=True) + 1e-6
    Zw = ((Z - mu) / sd).astype(np.float32)
    classes = sorted(np.unique(y).tolist())

    C, R = {}, {}
    for c in classes:
        p = Zw[y == c]
        cen = p.mean(0)
        C[c] = cen
        d = np.linalg.norm(p - cen, axis=1)
        R[c] = {q: float(np.quantile(d, q)) for q in Q_LIST + [0.25]}

    sub = np.random.default_rng(0).choice(len(Zw), min(5000, len(Zw)), replace=False)
    sil = float(silhouette_score(Zw[sub], y[sub]))

    rows = []
    for c in classes:
        p = Zw[y == c]
        cen = p.mean(0)
        d_all = np.linalg.norm(Zw - cen, axis=1)          # 전체 점의 중심거리
        d_in = np.linalg.norm(p - cen, axis=1)
        r90 = R[c][0.9]

        # ★ ball purity — 반경 공 안이 그 클래스로 채워져 있는가
        pur = {}
        for q in Q_LIST:
            m = d_all <= R[c][q]
            pur[q] = float((y[m] == c).mean()) if m.sum() else np.nan

        # 중심 집중도 — 2D 에서 반경 0.25·r90 안이면 균등일 때 6.25% 가 기대치
        conc = float((d_in / r90 < 0.25).mean() / 0.0625)

        # 다봉성 — 2성분 GMM 의 큰 쪽 가중치 (1 에 가까우면 단봉)
        g = GaussianMixture(2, random_state=0, n_init=3).fit(p)
        dom = float(max(g.weights_))
        sep = float(np.linalg.norm(g.means_[0] - g.means_[1]) / r90)

        # 코어 절단 시 남는 분산 (버리는 정보량)
        core = p[d_in <= R[c][0.3]]
        kept = float(np.trace(np.cov(core.T)) / np.trace(np.cov(p.T))) if len(core) > 3 else np.nan

        rows.append(dict(dataset=name, cls=c, n=len(p),
                         **{f"purity_q{q:g}": pur[q] for q in Q_LIST},
                         concentration=conc, dom_weight=dom, mode_sep_r90=sep,
                         core_kept_var=kept, r90=r90, silhouette=sil))
    return pd.DataFrame(rows), Zw, C, R


# ------------------------------ 실행 ------------------------------
all_rows, panels = [], {}
for name in DATASETS:
    log(f"[{name}]")
    Z, y = get_latent(name)
    df, Zw, C, R = diagnose(Z, y, name)
    all_rows.append(df)
    panels[name] = (Zw, y, C, R)
    log(df[["cls", "purity_q0.1", "purity_q0.3", "purity_q0.5",
            "concentration", "dom_weight", "core_kept_var"]].round(3).to_string(index=False))

res = pd.concat(all_rows, ignore_index=True)
res.to_csv(OUT, index=False, encoding="utf-8-sig")
log(f"\n저장: {OUT}")

# ------------------------------ 요약 ------------------------------
summ = (res.groupby("dataset")
        .agg(**{f"purity_q{q:g}": (f"purity_q{q:g}", "mean") for q in Q_LIST},
             concentration=("concentration", "mean"),
             dom_weight=("dom_weight", "mean"),
             core_kept_var=("core_kept_var", "mean"),
             silhouette=("silhouette", "first")))
summ = summ.reindex([d for d in DATASETS if d in summ.index])
log("\n" + "=" * 84)
log("전제 진단 요약 — '중심+반경' 방식이 성립하는가")
log("=" * 84)
log("purity  : 반경 공 안이 그 클래스로 채워진 비율. 1 이어야 '반경=클래스' 가 성립")
log("concentration: 1.0 이면 중심이 특별한 지점이 아님 (코어 개념 무의미)")
log("dom_weight   : 1 에 가까우면 단봉. 낮으면 중심 하나로 요약 불가")
log("core_kept_var: q=0.3 코어만 남겼을 때 보존되는 분산 (버리는 정보량의 역수)")
log("")
log(summ.round(3).to_string())

# ------------------------------ 그림 ------------------------------
n = len(panels)
fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.0))
axes = np.atleast_1d(axes)
for ax, (name, (Zw, y, C, R)) in zip(axes, panels.items()):
    ax.scatter(Zw[:, 0], Zw[:, 1], c=y, cmap="tab10", s=3, alpha=.45, linewidths=0)
    for c in sorted(np.unique(y).tolist()):
        ax.add_patch(plt.Circle(C[c], R[c][0.3], fill=False, ls="--", lw=1.1, color="black",
                                alpha=.65))
        ax.scatter(*C[c], s=70, marker="*", c="white", edgecolors="black", zorder=6)
    p = float(res[res.dataset == name]["purity_q0.3"].mean())
    ax.set_title(f"{name}\nq=0.3 공의 순도 {p*100:.1f}%", fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("raw pixel → UMAP-2D. 점선 = 클래스별 q=0.3 반경, ★ = 중심\n"
             "순도가 낮으면 '반경 안으로 밀기' 가 '그 클래스로 만들기' 를 뜻하지 않는다",
             fontsize=13, y=1.06)
plt.tight_layout()
plt.savefig(f"{REPORT}/premise_umap_panels.png", dpi=150, bbox_inches="tight")
log(f"\n저장: {REPORT}/premise_umap_panels.png")

# purity vs q 곡선
fig, ax = plt.subplots(figsize=(7.5, 5))
for name in panels:
    d = res[res.dataset == name]
    ax.plot(Q_LIST, [d[f"purity_q{q:g}"].mean() * 100 for q in Q_LIST], "-o", lw=2, ms=7,
            label=name)
ax.axhline(100, ls=":", c="gray", lw=1)
ax.set_xlabel("반경 분위수 q (작을수록 코어에 가까움)", fontsize=10.5)
ax.set_ylabel("공 안의 순도 (%)", fontsize=10.5)
ax.set_title("반경 제약이 클래스 제약을 뜻하는가", fontsize=12.5)
ax.grid(alpha=.25); ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(fontsize=10, frameon=False)
plt.tight_layout()
plt.savefig(f"{REPORT}/premise_purity_curve.png", dpi=150, bbox_inches="tight")
log(f"저장: {REPORT}/premise_purity_curve.png")
