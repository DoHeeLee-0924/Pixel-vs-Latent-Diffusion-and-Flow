#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""최종 통합 평가 — 픽셀 baseline vs UMAP 잠재를 정확도·다양성·시간 한 표에.

앞선 run_baseline_vs_umap.py 는 정확도와 시간만 쟀다. 여기서 두 가지를 채운다.

  1) 다양성 축을 양쪽에 공평하게 붙인다.
     생성물은 둘 다 '이미지'이므로, 이미지를 같은 방식으로 UMAP 잠재에 올린 뒤
     동일한 coverage / cov_area_ratio 를 잰다.
        픽셀 모델: 이미지 → umap.transform → z
        잠재 모델: z → 디코더 → 이미지 → umap.transform → z
     (잠재 모델의 raw z 를 그대로 쓰면 경로가 달라 불공평하다)

  2) truncation 을 평가 단계에서만 적용한다 (재학습 불필요).
     이건 잠재 경로에만 존재하는 손잡이다 — 픽셀 모델에는 당길 잠재점이 없다.

  python3 run_final_eval.py
"""
import math
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
import umap  # noqa: F401
from sklearn.neighbors import NearestNeighbors

import run_baseline_vs_umap as B   # 모델 정의·판정 함수를 그대로 재사용

ROOT, SAVE, RESULT = B.ROOT, B.SAVE, B.RESULT
device = B.device
OUT = f"{RESULT}/final_eval.csv"

N_ACC = int(os.environ.get("N_ACC", 100))    # digit 당 정확도용
N_DIV = int(os.environ.get("N_DIV", 300))    # digit 당 다양성용
TRUNC_Q = [None, 0.5, 0.3, 0.2, 0.1]


def log(m):
    print(m, flush=True)


log("[LOAD] UMAP / latent 통계 ...")
umap_model = joblib.load(f"{SAVE}/umap_model.joblib")
z_mu, z_std = np.load(f"{SAVE}/z_mu.npy"), np.load(f"{SAVE}/z_std.npy")
Z_train, y_train = np.load(f"{SAVE}/Z_train.npy"), np.load(f"{SAVE}/y_train.npy")
Z_w = (Z_train - z_mu) / z_std

CENTERS, RADII = {}, {}
for d in range(10):
    pts = Z_w[y_train == d]
    c = pts.mean(0)
    dist = np.linalg.norm(pts - c, axis=1)
    CENTERS[d] = c
    RADII[d] = {q: float(np.quantile(dist, q)) for q in [0.1, 0.2, 0.3, 0.5]}
centers_t = torch.tensor(np.stack([CENTERS[d] for d in range(10)]),
                         dtype=torch.float32, device=device)

dec = B.UMAPDecoder().to(device)
dec.load_state_dict(torch.load(f"{SAVE}/UMAPDecoder_v2_kl_wkl0p05.pt", map_location=device))
dec.eval()
umap_model.transform(np.zeros((2, 784), dtype=np.float32))   # numba JIT 예열
log("[LOAD] 완료")


def truncate(z, digit, q):
    if q is None:
        return z
    c, r = centers_t[digit], RADII[digit][q]
    diff = z - c
    dist = torch.norm(diff, dim=1, keepdim=True).clamp_min(1e-9)
    return c + diff * torch.clamp(torch.tensor(r, device=z.device) / dist, max=1.0)


def diversity(z_gen_w, digit, k=5):
    real = Z_w[y_train == digit]
    cg = np.atleast_2d(np.cov(z_gen_w.T)) + np.eye(2) * 1e-12
    cr = np.atleast_2d(np.cov(real.T)) + np.eye(2) * 1e-12
    area = float(np.sqrt(max(np.linalg.det(cg), 0) / max(np.linalg.det(cr), 1e-30)))
    sub = real if len(real) <= 3000 else real[np.random.default_rng(0).choice(len(real), 3000, replace=False)]
    d_rr, _ = NearestNeighbors(n_neighbors=k + 1).fit(sub).kneighbors(sub)
    d_rg, _ = NearestNeighbors(n_neighbors=1).fit(z_gen_w).kneighbors(sub)
    return area, float((d_rg[:, 0] <= d_rr[:, k]).mean())


@torch.no_grad()
def images_to_latent(x01):
    """이미지 → UMAP 잠재 (whitened). 양쪽 경로가 공유하는 유일한 인코딩."""
    z = umap_model.transform(x01.detach().cpu().numpy().reshape(-1, 784).astype(np.float32))
    return (z - z_mu) / z_std


def eval_one(gen_img_fn, label, extra=None):
    """gen_img_fn(y) -> [0,1] 이미지. 정확도/다양성/시간을 한 번에."""
    c = w = u = 0
    t_gen = 0.0
    divs, t_tr = [], 0.0
    for digit in range(10):
        n = max(N_ACC, N_DIV)
        ys = torch.full((n,), digit, device=device, dtype=torch.long)
        torch.cuda.synchronize(); t0 = time.time()
        x01 = gen_img_fn(ys)
        torch.cuda.synchronize(); t_gen += time.time() - t0
        cc, ww, uu = B.judge(x01[:N_ACC], ys[:N_ACC])
        c += cc; w += ww; u += uu
        t0 = time.time()
        zl = images_to_latent(x01[:N_DIV])
        t_tr += time.time() - t0
        divs.append(diversity(zl, digit))
    n = N_ACC * 10
    r = dict(label=label, accuracy=c / n * 100, wrong_rate=w / n * 100, unknown_rate=u / n * 100,
             cov_area_ratio=float(np.mean([d[0] for d in divs])),
             coverage=float(np.mean([d[1] for d in divs])),
             gen_sec_per1000=round(t_gen / (max(N_ACC, N_DIV) * 10) * 1000, 3),
             transform_sec=round(t_tr, 2))
    if extra:
        r.update(extra)
    return r


rows = []

# ---------------- 픽셀 baseline ----------------
for name, fn_name, ck in (("픽셀 DDPM", "ddim_pixel", "bvu_pixel_ddpm_ema.pt"),
                          ("픽셀 RF", "rf_pixel", "bvu_pixel_rf.pt")):
    p = f"{SAVE}/{ck}"
    if not os.path.exists(p):
        log(f"[SKIP] {name} — 체크포인트 없음 ({ck})"); continue
    m = B.CondUNet().to(device)
    m.load_state_dict(torch.load(p, map_location=device)); m.eval()
    sampler = getattr(B, fn_name)

    @torch.no_grad()
    def gen(ys, _m=m, _s=sampler):
        out = []
        for i in range(0, ys.size(0), 100):
            out.append((_s(_m, ys[i:i + 100]).clamp(-1, 1) + 1) / 2)
        return torch.cat(out)

    r = eval_one(gen, name, dict(space="pixel", center_lambda=np.nan, trunc_q="불가"))
    rows.append(r); log(f"  {name}: acc={r['accuracy']:.1f}% cov={r['coverage']:.3f} "
                        f"gen={r['gen_sec_per1000']:.2f}s/1000")
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")

# ---------------- UMAP 잠재 (λ × truncation) ----------------
for lam in (0, 2, 6):
    tag = "latent" if lam == 0 else f"latent_cg{lam}"
    for name, fn_name, ck in (("잠재 DDPM", "ddim_latent", f"bvu_{tag}_ddpm_ema.pt"),
                              ("잠재 RF", "rf_latent", f"bvu_{tag}_rf.pt")):
        p = f"{SAVE}/{ck}"
        if not os.path.exists(p):
            log(f"[SKIP] {name} λ={lam} — 체크포인트 없음 ({ck})"); continue
        m = B.CondMLP().to(device)
        m.load_state_dict(torch.load(p, map_location=device)); m.eval()
        sampler = getattr(B, fn_name)
        for q in TRUNC_Q:
            @torch.no_grad()
            def gen(ys, _m=m, _s=sampler, _q=q):
                out = []
                for i in range(0, ys.size(0), 100):
                    z = _s(_m, ys[i:i + 100])
                    out.append(dec(truncate(z, int(ys[i].item()), _q)))
                return torch.cat(out)

            r = eval_one(gen, f"{name} λ={lam}", dict(space="latent", center_lambda=lam,
                                                     trunc_q=("없음" if q is None else q)))
            rows.append(r)
            log(f"  {name} λ={lam} q={str(q):>5}: acc={r['accuracy']:5.1f}% "
                f"cov={r['coverage']:.3f} gen={r['gen_sec_per1000']:.2f}s/1000")
            pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")

log(f"\n저장: {OUT}")
print(pd.DataFrame(rows).round(3).to_string(index=False))
