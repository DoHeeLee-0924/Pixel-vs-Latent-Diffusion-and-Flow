#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""생성 모델이 필요한가 — 'UMAP 분포를 알면 그냥 뽑으면 되지 않나' 를 실제로 측정한다.

2026-08-14 회의 지적
--------------------
    "분포를 이미 안다면 생성 과정 없이 그냥 샘플링하면 되므로 생성 모델 자체가 불필요"

이건 논쟁할 게 아니라 돌려보면 끝나는 문제다. 생성 모델을 **전혀 쓰지 않고**
잠재 분포에서 직접 뽑아 디코딩한 것을, 100k step 학습한 DDPM/RF 와 같은 자로 잰다.

측정하는 null baseline (전부 학습 0초, 샘플링 0 NFE)
    real_full   : 실제 학습 latent 를 그대로 복원추출        ← 사실상 상한(oracle)
    real_core   : 실제 latent 중 반경 q 안쪽만 복원추출       ← '코어 학습'의 무학습 대응물
    gauss_full  : 클래스별 N(c, Σ) 적합 후 샘플링            ← 파라미터 5개/클래스
    gauss_core  : 위를 반경 q 로 truncate
    kde         : 클래스별 가우시안 KDE 적합 후 샘플링

이 중 하나라도 생성 모델을 이기면, MNIST+UMAP 에서 생성 모델의 기여는 없다.
그 경우 주장은 "코어 샘플링"이 아니라 "생성 모델 개선"으로 옮겨야 한다.

비교 대상은 sampling_guidance.csv / core_training.csv 와 **같은 경로·같은 지표**로
잰다 (z → 디코더 → 이미지 → umap.transform → z). 안 그러면 비교가 성립하지 않는다.

  python3 run_oracle_sampling.py
"""
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
import umap  # noqa: F401
from sklearn.neighbors import NearestNeighbors

import run_baseline_vs_umap as B

ROOT, SAVE, RESULT = B.ROOT, B.SAVE, B.RESULT
device = B.device
OUT = os.environ.get("OUT_CSV", f"{RESULT}/oracle_sampling.csv")

N_ACC = int(os.environ.get("N_ACC", 100))
N_DIV = int(os.environ.get("N_DIV", 300))
Q_LIST = [0.5, 0.3, 0.2, 0.1]
SEED = 0


def log(m):
    print(m, flush=True)


log("[LOAD] UMAP / latent / 디코더 ...")
t0 = time.time()
umap_model = joblib.load(f"{SAVE}/umap_model.joblib")
z_mu, z_std = np.load(f"{SAVE}/z_mu.npy"), np.load(f"{SAVE}/z_std.npy")
Z_train, y_train = np.load(f"{SAVE}/Z_train.npy"), np.load(f"{SAVE}/y_train.npy")
Z_w = ((Z_train - z_mu) / z_std).astype(np.float32)

CENTERS, RADII, COVS = {}, {}, {}
for d in range(10):
    pts = Z_w[y_train == d]
    c = pts.mean(0)
    CENTERS[d] = c
    COVS[d] = np.cov(pts.T)
    dist = np.linalg.norm(pts - c, axis=1)
    RADII[d] = {q: float(np.quantile(dist, q)) for q in Q_LIST}

dec = B.UMAPDecoder().to(device)
dec.load_state_dict(torch.load(f"{SAVE}/UMAPDecoder_v2_kl_wkl0p05.pt", map_location=device))
dec.eval()
umap_model.transform(np.zeros((2, 784), dtype=np.float32))
log(f"[LOAD] 완료 {time.time()-t0:.0f}s")


# ------------------------------ 지표 (기존 스크립트와 동일) ------------------------------
@torch.no_grad()
def images_to_latent(x01):
    z = umap_model.transform(x01.detach().cpu().numpy().reshape(-1, 784).astype(np.float32))
    return (z - z_mu) / z_std


def diversity(z_gen_w, digit, k=5):
    real = Z_w[y_train == digit]
    cg = np.atleast_2d(np.cov(z_gen_w.T)) + np.eye(2) * 1e-12
    cr = np.atleast_2d(np.cov(real.T)) + np.eye(2) * 1e-12
    area = float(np.sqrt(max(np.linalg.det(cg), 0) / max(np.linalg.det(cr), 1e-30)))
    sub = real if len(real) <= 3000 else real[np.random.default_rng(0).choice(len(real), 3000, replace=False)]
    d_rr, _ = NearestNeighbors(n_neighbors=k + 1).fit(sub).kneighbors(sub)
    d_rg, _ = NearestNeighbors(n_neighbors=1).fit(z_gen_w).kneighbors(sub)
    return area, float((d_rg[:, 0] <= d_rr[:, k]).mean())


def shell_stats(z_np, digit, q):
    if q is None:
        return np.nan, np.nan
    r = RADII[digit][q]
    d = np.linalg.norm(z_np - CENTERS[digit], axis=1) / r
    return float(np.mean(np.abs(d - 1.0) < 0.02)), float(np.mean(d > 1.02))


# ------------------------------ null baseline 샘플러 ------------------------------
def draw(method, digit, n, q, rng):
    """생성 모델을 전혀 쓰지 않고 잠재 분포에서 직접 뽑는다. (whitened)"""
    pts = Z_w[y_train == digit]
    c = CENTERS[digit]

    if method == "real_full":                     # 실제 분포 그 자체 — oracle 상한
        return pts[rng.choice(len(pts), n, replace=True)]

    if method == "real_core":                     # 코어 학습의 무학습 대응물
        d = np.linalg.norm(pts - c, axis=1)
        core = pts[d <= RADII[digit][q]]
        return core[rng.choice(len(core), n, replace=True)]

    if method in ("gauss_full", "gauss_core"):    # 파라미터 5개(평균2+공분산3)만 안다
        z = rng.multivariate_normal(c, COVS[digit], size=n).astype(np.float32)
        if method == "gauss_core":                # 반경 밖은 하드 클립 (truncation 과 동일)
            diff = z - c
            dist = np.linalg.norm(diff, axis=1, keepdims=True).clip(1e-9)
            z = c + diff * np.minimum(1.0, RADII[digit][q] / dist)
        return z

    if method == "kde":                           # 비모수 — 다봉분포도 따라간다
        base = pts[rng.choice(len(pts), n, replace=True)]
        h = len(pts) ** (-1.0 / 6.0)              # Scott's rule (d=2)
        return base + rng.multivariate_normal(np.zeros(2), COVS[digit] * h ** 2, size=n)

    raise ValueError(method)


def eval_method(method, q):
    c = w = u = 0
    divs, shells = [], []
    n = max(N_ACC, N_DIV)
    rng = np.random.default_rng(SEED)
    t_gen = t_dec = 0.0
    for digit in range(10):
        t0 = time.time()
        z_np = draw(method, digit, n, q, rng)
        t_gen += time.time() - t0
        shells.append(shell_stats(z_np, digit, q))

        z = torch.tensor(np.ascontiguousarray(z_np), dtype=torch.float32, device=device)
        torch.cuda.synchronize(); t0 = time.time()
        x01 = dec(z)
        torch.cuda.synchronize(); t_dec += time.time() - t0

        ys = torch.full((N_ACC,), digit, device=device, dtype=torch.long)
        cc, ww, uu = B.judge(x01[:N_ACC], ys)
        c += cc; w += ww; u += uu
        divs.append(diversity(images_to_latent(x01[:N_DIV]), digit))

    tot = N_ACC * 10
    sh = np.array(shells, dtype=float)
    return dict(method=method, trunc_q=("없음" if q is None else q),
                accuracy=c / tot * 100, wrong_rate=w / tot * 100, unknown_rate=u / tot * 100,
                cov_area_ratio=float(np.mean([d[0] for d in divs])),
                coverage=float(np.mean([d[1] for d in divs])),
                shell_frac=float(np.nanmean(sh[:, 0])),
                outside_frac=float(np.nanmean(sh[:, 1])),
                gen_sec_per1000=round(t_gen / (n * 10) * 1000, 4),
                decode_sec_per1000=round(t_dec / (n * 10) * 1000, 4),
                train_seconds=0.0, n_eval=tot)


CONDS = ([("real_full", None), ("gauss_full", None), ("kde", None)] +
         [(m, q) for q in Q_LIST for m in ("real_core", "gauss_core")])

rows = []
for m, q in CONDS:
    r = eval_method(m, q)
    rows.append(r)
    log(f"  {m:>11} q={str(q):>4} | acc={r['accuracy']:5.1f}%  cov={r['coverage']:.3f}  "
        f"area={r['cov_area_ratio']:.3f}  shell={r['shell_frac']:.3f}  "
        f"gen={r['gen_sec_per1000']:.4f}s/1000")
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")

log(f"\n저장: {OUT}")
d = pd.DataFrame(rows)
log(d[["method", "trunc_q", "accuracy", "wrong_rate", "unknown_rate",
       "coverage", "cov_area_ratio", "gen_sec_per1000"]].round(3).to_string(index=False))

# ------------------------------ 생성 모델과 정면 비교 ------------------------------
log("\n" + "=" * 78)
log("생성 모델과 같은 자로 비교 — 파레토 최전선에 누가 올라가는가")
log("=" * 78)
try:
    sg = pd.read_csv(f"{RESULT}/sampling_guidance.csv", encoding="utf-8-sig")
    ctr = pd.read_csv(f"{RESULT}/core_training.csv", encoding="utf-8-sig")
    gen = []
    for _, r in sg.iterrows():
        if pd.isna(r.accuracy):
            continue
        gen.append(dict(출처=f"생성모델 {r.label}", 조건=f"{r['mode']} q={r.trunc_q}",
                        accuracy=r.accuracy, coverage=r.coverage))
    agg = (ctr[ctr.trunc_q == "없음"]
           .groupby(["model", "center_lambda", "data_mode", "q_train"])
           [["accuracy", "coverage"]].mean().reset_index())
    for _, r in agg.iterrows():
        gen.append(dict(출처=f"생성모델 {r.model} λ={r.center_lambda:g}",
                        조건=f"{r.data_mode} q_train={r.q_train:g}",
                        accuracy=r.accuracy, coverage=r.coverage))
    for _, r in d.iterrows():
        gen.append(dict(출처="★ 생성모델 없음", 조건=f"{r.method} q={r.trunc_q}",
                        accuracy=r.accuracy, coverage=r.coverage))

    allp = pd.DataFrame(gen).sort_values("coverage", ascending=False)
    best, front = -1, []
    for _, r in allp.iterrows():
        if r.accuracy > best:
            best = r.accuracy
            front.append(r)
    fr = pd.DataFrame(front)
    log(f"\n전체 {len(allp)}개 조건의 파레토 최전선 {len(fr)}점:")
    log(fr.round(3).to_string(index=False))
    n_null = fr.출처.str.startswith("★").sum()
    log(f"\n최전선 {len(fr)}점 중 '생성 모델 없음' 이 {n_null}점 "
        f"({n_null/len(fr)*100:.0f}%)")
except FileNotFoundError as e:
    log(f"[SKIP] 비교용 CSV 없음: {e}")
