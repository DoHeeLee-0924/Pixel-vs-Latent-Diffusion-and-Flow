#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""샘플링 후 truncation 스윕 — 학습 없이 '반경을 조이면 정확도가 오르는가'를 검증한다.

배경
----
생성 latent 가 실제 분포의 q 분위 안에 있으면 정확도가 사실상 100% 다
(캐시 분석: q=0.1 / 0.2 에서 10개 digit 전원 100%).
umap_decode(z) 는 z 만의 순수 함수이므로, 최종 z 를 코어로 밀어 넣으면
정확도는 구조적으로 보장된다. 그 상한을 재학습 없이 확인한다.

truncation:
    z' = c + (z - c) * min(1, r_q / ||z - c||)
    → 모든 샘플이 반경 r_q 안으로 들어온다 (안쪽 샘플은 건드리지 않음)

두 모델을 같이 돌리는 이유
    center guidance 없이 truncation 만으로도 같은 정확도가 나온다면,
    "정확도" 단독으로는 center guidance 의 기여를 주장할 수 없다.
    그 경우 정확도-다양성 곡선에서의 우위로 주장을 옮겨야 한다.

  python3 run_truncation_sweep.py
  N_EVAL=50 python3 run_truncation_sweep.py      # 빠르게
"""
import math
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import umap  # noqa: F401  (joblib 역직렬화에 필요)
from sklearn.neighbors import NearestNeighbors

ROOT = "/home/ldh3122/SCLAB_2026FW"
SAVE = f"{ROOT}/saved_models"
RESULT = f"{ROOT}/experiment_results"
OUT_CSV = f"{RESULT}/truncation_sweep_results.csv"

N_EVAL = int(os.environ.get("N_EVAL", 100))     # digit 당 디코딩(분류)용
N_DIV = int(os.environ.get("N_DIV", 300))       # digit 당 다양성 지표용 (디코딩 불필요)
DDIM_STEPS = 150
UNKNOWN_THRESHOLD = 0.80
Q_LIST = [None, 0.5, 0.3, 0.2, 0.1]             # None = truncation 없음

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- v2 스크립트와 동일한 정의 (규약이 다르면 모델이 깨진다) ----------
def sinusoidal_emb(t, dim=128):
    half = dim // 2
    # NOTE: v2 는 '/ half'. reduced_lambda 쪽은 '/(half-1)' 이라 서로 다르다.
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device).float() / half)
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class CondMLP(nn.Module):
    def __init__(self, k, emb_dim=128, hidden=512):
        super().__init__()
        self.k = k
        self.yemb = nn.Embedding(10, emb_dim)
        self.temb = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(),
                                  nn.Linear(emb_dim, emb_dim))
        self.net = nn.Sequential(nn.Linear(k + emb_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, k))

    def forward(self, z, t, y):
        emb = self.temb(sinusoidal_emb(t, self.yemb.embedding_dim) + self.yemb(y))
        return self.net(torch.cat([z, emb], dim=1))


class MNISTClassifierWithUnknown(nn.Module):
    def __init__(self, out_dim=11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(128 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, out_dim))

    def forward(self, x):
        return self.net(x)


def cosine_beta_schedule(T, s=0.008):
    x = torch.linspace(0, T, T + 1, device=device)
    ac = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    return (1 - (ac[1:] / ac[:-1])).clamp(1e-4, 0.999)


T = 100
abar = torch.cumprod(1 - cosine_beta_schedule(T), dim=0)


@torch.no_grad()
def ddim_sample(model, y, k, steps=DDIM_STEPS):
    z = torch.randn(y.size(0), k, device=device)
    idx = torch.linspace(T - 1, 0, steps, device=device).long()
    for i in range(len(idx) - 1):
        ti, tj = idx[i].item(), idx[i + 1].item()
        eps = model(z, torch.full((y.size(0),), ti / (T - 1), device=device), y)
        a_t, a_s = abar[ti], abar[tj]
        z0 = (z - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        z = torch.sqrt(a_s) * z0 + torch.sqrt(1 - a_s) * eps
    return z


# ---------------------------- 데이터 / 자원 ----------------------------
print("[LOAD] UMAP / 분류기 / latent ...", flush=True)
t0 = time.time()
umap_model = joblib.load(f"{SAVE}/umap_model.joblib")
y_train = np.load(f"{SAVE}/y_train.npy")
Z_train = np.load(f"{SAVE}/Z_train.npy")
z_mu, z_std = np.load(f"{SAVE}/z_mu.npy"), np.load(f"{SAVE}/z_std.npy")
Z_w = (Z_train - z_mu) / z_std
umap_dim = Z_train.shape[1]

clf = MNISTClassifierWithUnknown().to(device)
ck = torch.load(f"{SAVE}/clf_unknown.pt", map_location=device)
clf.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
clf.eval()
[p.requires_grad_(False) for p in clf.parameters()]
print(f"[LOAD] 완료 {time.time()-t0:.0f}s | device={device}", flush=True)

# 클래스별 중심과 분위 반경 (whitened, 전체 학습 데이터 기준)
CENTERS, RADII = {}, {}
for d in range(10):
    pts = Z_w[y_train == d]
    c = pts.mean(0)
    dist = np.linalg.norm(pts - c, axis=1)
    CENTERS[d] = c
    RADII[d] = {q: float(np.quantile(dist, q)) for q in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]}
centers_t = torch.tensor(np.stack([CENTERS[d] for d in range(10)]),
                         dtype=torch.float32, device=device)


def truncate(z, digit, q):
    """반경 r_q 밖 샘플만 안쪽으로 끌어당긴다."""
    if q is None:
        return z
    c = centers_t[digit]
    r = RADII[digit][q]
    diff = z - c
    dist = torch.norm(diff, dim=1, keepdim=True).clamp_min(1e-9)
    return c + diff * torch.clamp(torch.tensor(r, device=z.device) / dist, max=1.0)


@torch.no_grad()
def decode_and_classify(z_w):
    z_np = z_w.detach().cpu().numpy() * z_std + z_mu
    x = np.clip(umap_model.inverse_transform(z_np), 0, 1)
    x = torch.tensor(x, dtype=torch.float32, device=device).view(-1, 1, 28, 28)
    prob = torch.softmax(clf(x), dim=1)
    conf, pred = prob[:, :10].max(dim=1)
    pred = torch.where(conf >= UNKNOWN_THRESHOLD, pred, torch.full_like(pred, 10))
    return pred.cpu().numpy(), conf.cpu().numpy()


def diversity(gen, digit, k=5):
    real = Z_w[y_train == digit]
    cg = np.atleast_2d(np.cov(gen.T)) + np.eye(gen.shape[1]) * 1e-12
    cr = np.atleast_2d(np.cov(real.T)) + np.eye(real.shape[1]) * 1e-12
    area = float(np.sqrt(max(np.linalg.det(cg), 0) / max(np.linalg.det(cr), 1e-30)))
    sub = real if len(real) <= 3000 else real[np.random.default_rng(0).choice(len(real), 3000, replace=False)]
    nn_r = NearestNeighbors(n_neighbors=k + 1).fit(sub)
    d_rr, _ = nn_r.kneighbors(sub)
    d_rg, _ = NearestNeighbors(n_neighbors=1).fit(gen).kneighbors(sub)
    return area, float((d_rg[:, 0] <= d_rr[:, k]).mean())


MODELS = {
    "CenterGuided_lam6": f"{SAVE}/Center_DDPM_Generalized_100k_v2_ddpm_centerguided_ratio100_seed0_lambda6p0_radius_norm_steps100000_ddim150.pt",
    "NoCenter":          f"{SAVE}/Center_DDPM_Generalized_100k_v2_ddpm_nocenter_ratio100_seed0_steps100000_ddim150.pt",
}

rows = []
for mname, mpath in MODELS.items():
    model = CondMLP(k=umap_dim).to(device)
    model.load_state_dict(torch.load(mpath, map_location=device))
    model.eval()
    print(f"\n=== {mname} ===", flush=True)

    # 같은 샘플 풀에 truncation 만 다르게 적용한다 (짝지어 비교)
    torch.manual_seed(0)
    pool = {d: ddim_sample(model, torch.full((max(N_EVAL, N_DIV),), d, device=device,
                                             dtype=torch.long), umap_dim)
            for d in range(10)}

    for q in Q_LIST:
        t0 = time.time()
        st, div = [], []
        for d in range(10):
            z = truncate(pool[d], d, q)
            pred, conf = decode_and_classify(z[:N_EVAL])
            for i in range(N_EVAL):
                st.append("unknown" if pred[i] == 10 else ("correct" if pred[i] == d else "wrong"))
            a, cov = diversity(z[:N_DIV].cpu().numpy(), d)
            div.append((a, cov))
        s = pd.Series(st)
        r = dict(model=mname, trunc_q=("none" if q is None else q),
                 accuracy=(s == "correct").mean() * 100,
                 wrong_rate=(s == "wrong").mean() * 100,
                 unknown_rate=(s == "unknown").mean() * 100,
                 cov_area_ratio=float(np.mean([x[0] for x in div])),
                 coverage=float(np.mean([x[1] for x in div])),
                 n_eval=N_EVAL * 10, seconds=round(time.time() - t0, 1))
        rows.append(r)
        print(f"  q={str(q):>5} | acc={r['accuracy']:5.1f}%  wrong={r['wrong_rate']:4.1f}  "
              f"unknown={r['unknown_rate']:4.1f}  cov_area={r['cov_area_ratio']:.3f}  "
              f"coverage={r['coverage']:.3f}  ({r['seconds']:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print("\n저장:", OUT_CSV)
print(pd.DataFrame(rows).round(3).to_string(index=False))
