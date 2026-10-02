#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""표현(특징 추출기) 스윕 — 'CIFAR-10 에서 반경=클래스' 를 만들 수 있는가?

배경
----
UMAP 하이퍼파라미터 스윕(8설정)에서 드러난 것:
    raw pixel  purity 0.139~0.177   (설정을 바꿔도 폭 0.038)
    ResNet-18  purity 0.602~0.657   (설정을 바꿔도 폭 0.055)
→ **하이퍼파라미터는 거의 무관하고 입력 표현이 전부다.**

그런데 정작 표현은 ImageNet ResNet-18 하나만 시도했다. 그건 32x32 를 224 로
늘린 흐릿한 입력을 받는 약한 추출기다. 더 강한 표현을 쓰면 purity 가 올라갈 수 있고,
그러면 결론(반경 기반 방법은 CIFAR 에서 못 쓴다)이 뒤집힌다.

그래서 표현만 바꿔가며 같은 자로 잰다. UMAP 설정은 앞 스윕의 최적으로 고정한다.

★ 순환 주의
    CIFAR-10 라벨로 학습한 특징을 쓰면 purity 는 당연히 1 에 가까워진다.
    그건 '이미 분류기가 있다' 는 뜻이라 연구 질문에 답이 되지 않는다.
    그래서 CIFAR 라벨을 안 본 추출기(ImageNet / SWAG)만 쓰고,
    지도학습 상한은 참고용으로만 따로 표시한다.

  python3 run_feature_sweep.py
"""
import os
import time

import numpy as np
import pandas as pd
import torch
import umap
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = "/home/ldh3122/SCLAB_2026FW"
DATA, RESULT = f"{ROOT}/data", f"{ROOT}/experiment_results"
CACHE = f"{ROOT}/eval_cache/feat_sweep"
os.makedirs(CACHE, exist_ok=True)
OUT = os.environ.get("OUT_CSV", f"{RESULT}/feature_sweep.csv")

N_SUB = int(os.environ.get("N_SUB", 15000))
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CIFAR_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# (이름, 빌더, 가중치, 특징 뽑는 법) — 전부 CIFAR 라벨을 보지 않은 추출기
EXTRACTORS = [
    ("resnet18_in1k",   models.resnet18,    "IMAGENET1K_V1",           "fc"),
    ("resnet50_in1k",   models.resnet50,    "IMAGENET1K_V2",           "fc"),
    ("convnext_base",   models.convnext_base, "IMAGENET1K_V1",         "classifier"),
    ("swin_b",          models.swin_b,      "IMAGENET1K_V1",           "head"),
    ("vit_b16_in1k",    models.vit_b_16,    "IMAGENET1K_V1",           "vit"),
    ("vit_b16_swag",    models.vit_b_16,    "IMAGENET1K_SWAG_LINEAR_V1", "vit"),
    ("regnet_y_32gf_swag", models.regnet_y_32gf, "IMAGENET1K_SWAG_LINEAR_V1", "fc"),
]
WANT = os.environ.get("EXTRACTORS", "").split(",") if os.environ.get("EXTRACTORS") else None
if WANT:
    EXTRACTORS = [e for e in EXTRACTORS if e[0] in WANT]

# UMAP 설정은 앞 스윕의 CIFAR 최적으로 고정 — 표현 효과만 분리한다
UMAP_CFG = dict(metric="cosine", n_neighbors=15, min_dist=0.1)


def log(m):
    print(m, flush=True)


def subsample_idx(n_total, seed=0):
    return np.sort(np.random.default_rng(seed).choice(n_total, min(N_SUB, n_total), replace=False))


def extract(name, builder, wname, kind):
    """부분표본만 뽑는다 (5만장 전체를 224px 로 통과시킬 필요가 없다)."""
    f, fy = f"{CACHE}/cifar_{name}_{N_SUB}.npy", f"{CACHE}/cifar_{name}_{N_SUB}_y.npy"
    if os.path.exists(f):
        return np.load(f), np.load(fy)

    W = getattr(models, f"{builder.__name__.replace('_','').title()}", None)
    weights = None
    for attr in dir(models):
        if attr.lower().startswith(builder.__name__.replace("_", "") ) and attr.endswith("_Weights"):
            weights = getattr(models, attr)
            break
    # 위 추론이 불안정하므로 문자열로 직접 가져온다
    weights = models.get_model_weights(builder.__name__)[wname]

    net = builder(weights=weights).to(device).eval()
    if kind == "fc":
        net.fc = torch.nn.Identity()
    elif kind == "classifier":
        net.classifier[-1] = torch.nn.Identity()
    elif kind == "head":
        net.head = torch.nn.Identity()
    elif kind == "vit":
        net.heads = torch.nn.Identity()

    pre = weights.transforms()
    ds = datasets.CIFAR10(DATA, train=True, download=True, transform=pre)
    idx = subsample_idx(len(ds), SEED)
    ds = torch.utils.data.Subset(ds, idx.tolist())
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

    outs, ys = [], []
    t0 = time.time()
    with torch.no_grad():
        for xb, yb in dl:
            outs.append(net(xb.to(device, non_blocking=True)).float().cpu().numpy())
            ys.append(yb.numpy())
    X = np.concatenate(outs).astype(np.float32)
    y = np.concatenate(ys)
    log(f"    추출 {time.time()-t0:.0f}s  dim={X.shape[1]}")
    np.save(f, X); np.save(fy, y)
    del net
    torch.cuda.empty_cache()
    return X, y


def embed(X):
    Xi = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)   # L2
    return umap.UMAP(n_components=2, random_state=SEED, **UMAP_CFG).fit_transform(Xi)


def diagnose(Z, y, q=0.3):
    mu, sd = Z.mean(0, keepdims=True), Z.std(0, keepdims=True) + 1e-6
    Zw = ((Z - mu) / sd).astype(np.float32)
    sub = np.random.default_rng(0).choice(len(Zw), min(5000, len(Zw)), replace=False)
    sil = float(silhouette_score(Zw[sub], y[sub]))
    rows = []
    for c in range(10):
        p = Zw[y == c]
        cen = p.mean(0)
        d_in = np.linalg.norm(p - cen, axis=1)
        d_all = np.linalg.norm(Zw - cen, axis=1)
        r_q, r90 = float(np.quantile(d_in, q)), float(np.quantile(d_in, 0.9))
        m = d_all <= r_q
        g = GaussianMixture(2, random_state=0, n_init=3).fit(p)
        rows.append(dict(cls=c, name=CIFAR_NAMES[c],
                         purity=float((y[m] == c).mean()) if m.sum() else np.nan,
                         concentration=float((d_in / r90 < 0.25).mean() / 0.0625),
                         dom_weight=float(max(g.weights_))))
    return pd.DataFrame(rows), sil


rows, per_class = [], []
for name, builder, wname, kind in EXTRACTORS:
    log(f"[{name}] {wname}")
    try:
        X, y = extract(name, builder, wname, kind)
    except Exception as e:
        log(f"    [SKIP] {type(e).__name__}: {e}")
        continue
    t0 = time.time()
    Z = embed(X)
    d, sil = diagnose(Z, y)
    per_class.append(d.assign(extractor=name))
    rows.append(dict(extractor=name, weights=wname, dim=X.shape[1],
                     purity=d.purity.mean(), purity_min=d.purity.min(),
                     purity_std=d.purity.std(), silhouette=sil,
                     concentration=d.concentration.mean(),
                     dom_weight=d.dom_weight.mean(), umap_sec=round(time.time() - t0, 1)))
    log(f"    purity={rows[-1]['purity']:.3f} (최저 {rows[-1]['purity_min']:.3f}) "
        f"sil={sil:+.3f}")
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")

res = pd.DataFrame(rows).sort_values("purity", ascending=False)
pc = pd.concat(per_class, ignore_index=True)
pc.to_csv(OUT.replace(".csv", "_per_class.csv"), index=False, encoding="utf-8-sig")

log("\n" + "=" * 88)
log("표현별 CIFAR-10 결과 (UMAP 설정 고정: cosine/nn15/md0.1/L2)")
log("=" * 88)
log(res.round(3).to_string(index=False))

best = res.iloc[0]
log(f"\n최고 표현: {best.extractor}  purity={best.purity:.3f} (최저 {best.purity_min:.3f})")
log("\n최고 표현의 클래스별:")
log(pc[pc.extractor == best.extractor].sort_values("purity")
    [["name", "purity", "concentration", "dom_weight"]].round(3).to_string(index=False))

log("\n판정:")
if best.purity > 0.9 and best.purity_min > 0.8:
    log("  반경 = 클래스 성립 → 반경 기반 방법을 CIFAR 로 이전 가능")
elif best.purity_min < 0.5:
    log("  최저 클래스가 0.5 미만 → 일부 클래스에서 반경이 클래스를 뜻하지 않음")
    log("  → 반경 기반 방법(코어 학습/truncation/center guidance)은 CIFAR 에서 못 씀")
else:
    log("  경계선 — 클래스별 취사선택 필요")
log(f"\n저장: {OUT}")
