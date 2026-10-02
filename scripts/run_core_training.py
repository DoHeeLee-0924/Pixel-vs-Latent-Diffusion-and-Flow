#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""실험 1 — 코어 데이터로 학습 (사후 truncation 을 학습으로 옮긴다).

문제
----
truncation 은 사후처리다. 반경 제약을 학습 단계에 넣으면 어떻게 되는가?

세워야 할 가설 (정확도가 오르는가? 가 아니다)
--------------------------------------------
목표 분포를 코어로 좁히면 정확도↑ 다양성↓ 는 거의 자명하다. 그건 truncation 이
하던 일을 학습으로 옮긴 것뿐이고, 곡선 위의 같은 자리로 이동하면 얻은 게 없다.
검증할 것은:

    같은 coverage 에서 코어 학습이 사후 truncation 보다 정확도가 높은가
    = 정확도-다양성 곡선 자체가 올라가는가

메커니즘 가설: truncation 은 반경 밖 점을 전부 정확히 r_q 에 얹어 경계 shell 을
만든다. 코어 학습은 매끄러운 밀도를 학습하므로 shell 이 없다.

반대 위험: 학습 데이터를 잘라도 생성이 그 안에 머문다는 보장이 없다. 노이즈
prior 는 여전히 넓고 MLP 는 매끄럽게 외삽한다. 그 경우 "학습 시 데이터 절단은
생성 분포를 제어하지 못한다" 가 결론이 되며, 그것도 보고할 가치가 있다.

★ 반드시 필요한 대조군 — random-n
--------------------------------
generalization_repeated_results.csv 에서 i.i.d. 랜덤 subsample 은 ratio 0.1~1.0
전 구간에서 정확도가 평평했다 (85~89%, seed 5개). 즉 "데이터 양"은 무관하다.
그러므로 코어 절단의 효과는 전부 "분포 변화"로 귀속되어야 하는데, 그러려면
같은 n 을 랜덤으로 뽑은 조건을 짝지어 돌려야 한다.

  data_mode = "core" : 중심에서 가까운 순 하위 q 비율   (분포를 자른다)
  data_mode = "rand" : 같은 개수를 클래스별 랜덤 추출   (양만 줄인다 — 대조군)
  data_mode = "full" : q=1.0 (core/rand 가 동일하므로 한 번만)

★ 평가 기준은 전부 원본 전체 데이터로 고정한다
--------------------------------------------
CENTERS / RADII / UMAP / 디코더 / 분류기 모두 고정. 코어 학습 모델을 코어 기준
반경으로 평가하면 자기 채점이 되어 결과가 무의미해진다. coverage 도 반드시
전체 실제 분포 대비로 잰다 (코어만 덮고 100% 가 나오면 안 되므로).

  python3 run_core_training.py --pilot        # seed 1개, 20k step (~1시간)
  python3 run_core_training.py                # 본 실험
"""
import argparse
import math
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import umap  # noqa: F401
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset

import run_baseline_vs_umap as B

ROOT, SAVE, RESULT = B.ROOT, B.SAVE, B.RESULT
device = B.device
OUT = os.environ.get("OUT_CSV", f"{RESULT}/core_training.csv")
CKDIR = os.environ.get("CKDIR", f"{SAVE}/core_training")
os.makedirs(CKDIR, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--pilot", action="store_true", help="seed 1개 / 20k step 로 축소")
ap.add_argument("--max-steps", type=int, default=None)
ap.add_argument("--no-train", action="store_true", help="학습 건너뛰고 저장된 체크포인트만 평가")
A = ap.parse_args()

MAX_STEPS = A.max_steps or (20000 if A.pilot else 100000)
SEEDS = [0] if A.pilot else [0, 42, 100]
Q_TRAIN = [float(x) for x in os.environ.get("Q_TRAIN", "1.0,0.9,0.7,0.5,0.3").split(",")]
LAMBDAS = [float(x) for x in os.environ.get("LAMBDAS", "0.0,6.0").split(",")]
TRUNC_Q_EVAL = [None, 0.3, 0.1]        # 학습 조건별 곡선을 그리기 위한 최소 3점
N_ACC = int(os.environ.get("N_ACC", 100))
N_DIV = int(os.environ.get("N_DIV", 300))
BATCH, LR = B.BATCH, B.LR


def log(m):
    print(m, flush=True)


# ------------------------------ 자원 ------------------------------
log("[LOAD] UMAP / latent / 디코더 ...")
t0 = time.time()
umap_model = joblib.load(f"{SAVE}/umap_model.joblib")
z_mu, z_std = np.load(f"{SAVE}/z_mu.npy"), np.load(f"{SAVE}/z_std.npy")
Z_train, y_train = np.load(f"{SAVE}/Z_train.npy"), np.load(f"{SAVE}/y_train.npy")
Z_w = ((Z_train - z_mu) / z_std).astype(np.float32)

# 전체 데이터 기준 — 평가에도, center guidance 정의에도 이것만 쓴다.
CENTERS, RADII = {}, {}
for d in range(10):
    pts = Z_w[y_train == d]
    c = pts.mean(0)
    dist = np.linalg.norm(pts - c, axis=1)
    CENTERS[d] = c
    RADII[d] = {q: float(np.quantile(dist, q)) for q in [0.1, 0.2, 0.3, 0.5, 0.9]}
centers_t = torch.tensor(np.stack([CENTERS[d] for d in range(10)]),
                         dtype=torch.float32, device=device)
# center guidance 용 반경은 B.run() 과 동일하게 전체 데이터 90% 분위로 고정한다.
# (조건마다 바뀌면 lambda 의 의미가 조건마다 달라진다)
radii_cg_t = torch.tensor(np.array([RADII[d][0.9] for d in range(10)]),
                          dtype=torch.float32, device=device)

dec = B.UMAPDecoder().to(device)
dec.load_state_dict(torch.load(f"{SAVE}/UMAPDecoder_v2_kl_wkl0p05.pt", map_location=device))
dec.eval()
umap_model.transform(np.zeros((2, 784), dtype=np.float32))
log(f"[LOAD] 완료 {time.time()-t0:.0f}s | device={device} | max_steps={MAX_STEPS} seeds={SEEDS}")


# ------------------------------ 데이터 부분집합 ------------------------------
def build_subset(q, data_mode, seed):
    """클래스별로 같은 비율을 남긴다 (클래스 불균형이 생기지 않게).

    core: 중심거리 하위 q 비율 — r_q 가 거리의 q 분위수이므로
          '||z-c|| <= r_q' 와 정확히 같으면서 개수가 딱 떨어진다.
    rand: 같은 개수를 랜덤 — 분포는 보존하고 양만 줄이는 대조군.
    """
    rng = np.random.default_rng(seed)
    keep = []
    for d in range(10):
        w = np.where(y_train == d)[0]
        n = max(BATCH, int(round(len(w) * q)))
        if data_mode == "full" or n >= len(w):
            keep.append(w); continue
        if data_mode == "core":
            dist = np.linalg.norm(Z_w[w] - CENTERS[d], axis=1)
            keep.append(w[np.argsort(dist)[:n]])
        elif data_mode == "rand":
            keep.append(rng.choice(w, n, replace=False))
        else:
            raise ValueError(data_mode)
    return np.concatenate(keep)


# ------------------------------ 학습 ------------------------------
def train(idx, center_lambda, seed, ck_ddpm, ck_rf):
    """B.run() 의 latent 분기와 동일한 루프. 부분집합·시드만 다르다."""
    torch.manual_seed(seed)
    ds = TensorDataset(torch.tensor(Z_w[idx]), torch.tensor(y_train[idx], dtype=torch.long))
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0,
                    pin_memory=True, drop_last=True)
    ddpm, rf = B.CondMLP().to(device), B.CondMLP().to(device)
    opt_d = torch.optim.AdamW(ddpm.parameters(), lr=LR, weight_decay=1e-4)
    opt_r = torch.optim.AdamW(rf.parameters(), lr=LR, weight_decay=1e-4)
    ema = B.EMA(ddpm, decay=0.999)

    it, step = iter(dl), 0
    t_start = time.time()
    while step < MAX_STEPS:
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl); x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        bs = x.size(0)
        lam = B.center_lambda_schedule(step + 1, MAX_STEPS, center_lambda) if center_lambda > 0 else 0.0

        ti = torch.randint(0, B.T, (bs,), device=device)
        eps = torch.randn_like(x)
        a = B.abar[ti].view(-1, 1)
        xt = torch.sqrt(a) * x + torch.sqrt(1 - a) * eps
        eps_hat = ddpm(xt, ti.float() / (B.T - 1), y)
        loss_d = F.mse_loss(eps_hat, eps)
        if lam > 0:
            z0_hat = (xt - torch.sqrt(1 - a) * eps_hat) / torch.sqrt(a)
            loss_d = loss_d + lam * B.center_guidance_loss(z0_hat, y, centers_t, radii_cg_t)
        opt_d.zero_grad(set_to_none=True); loss_d.backward()
        torch.nn.utils.clip_grad_norm_(ddpm.parameters(), max_norm=1.0)
        opt_d.step(); ema.update(ddpm)

        x0 = torch.randn_like(x)
        tt = torch.rand(bs, device=device)
        tv = tt.view(-1, 1)
        xt_r = (1 - tv) * x0 + tv * x
        v_hat = rf(xt_r, tt, y)
        loss_r = F.mse_loss(v_hat, x - x0)
        if lam > 0:
            x1_hat = xt_r + (1 - tv) * v_hat
            loss_r = loss_r + lam * B.center_guidance_loss(x1_hat, y, centers_t, radii_cg_t)
        opt_r.zero_grad(set_to_none=True); loss_r.backward()
        torch.nn.utils.clip_grad_norm_(rf.parameters(), max_norm=1.0)
        opt_r.step()
        step += 1

    ema_model = B.CondMLP().to(device)
    ema.copy_to(ema_model)
    torch.save(ema_model.state_dict(), ck_ddpm)
    torch.save(rf.state_dict(), ck_rf)
    return round(time.time() - t_start, 1), len(idx)


# ------------------------------ 평가 ------------------------------
def truncate(z, digit, q):
    if q is None:
        return z
    c, r = centers_t[digit], RADII[digit][q]
    diff = z - c
    d = torch.norm(diff, dim=1, keepdim=True).clamp_min(1e-9)
    return c + diff * torch.clamp(torch.tensor(r, device=z.device) / d, max=1.0)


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


def shell_stats(z, digit, q_ref=0.3):
    """반경 q_ref 기준 경계 링 비율 — truncation 아티팩트를 재는 축.
    코어 학습 모델에는 링이 없어야 한다."""
    r = RADII[digit][q_ref]
    d = torch.norm(z - centers_t[digit], dim=1).cpu().numpy() / r
    return float(np.mean(np.abs(d - 1.0) < 0.02)), float(np.mean(d > 1.02)), float(d.mean())


@torch.no_grad()
def evaluate_model(ck_path, kind, seed):
    m = B.CondMLP().to(device)
    m.load_state_dict(torch.load(ck_path, map_location=device))
    m.eval()
    sampler = B.rf_latent if kind == "rf" else B.ddim_latent
    n = max(N_ACC, N_DIV)

    pool = {}
    for digit in range(10):
        torch.manual_seed(1000 + seed * 10 + digit)   # 조건 간 동일 노이즈
        pool[digit] = sampler(m, torch.full((n,), digit, device=device, dtype=torch.long))

    out = []
    for q in TRUNC_Q_EVAL:
        c = w = u = 0
        divs, shells = [], []
        for digit in range(10):
            z = truncate(pool[digit], digit, q)
            shells.append(shell_stats(z, digit))
            x01 = dec(z)
            ys = torch.full((N_ACC,), digit, device=device, dtype=torch.long)
            cc, ww, uu = B.judge(x01[:N_ACC], ys)
            c += cc; w += ww; u += uu
            divs.append(diversity(images_to_latent(x01[:N_DIV]), digit))
        tot = N_ACC * 10
        sh = np.array(shells)
        out.append(dict(trunc_q=("없음" if q is None else q),
                        accuracy=c / tot * 100, wrong_rate=w / tot * 100,
                        unknown_rate=u / tot * 100,
                        cov_area_ratio=float(np.mean([d[0] for d in divs])),
                        coverage=float(np.mean([d[1] for d in divs])),
                        shell_frac_q03=float(sh[:, 0].mean()),
                        outside_frac_q03=float(sh[:, 1].mean()),
                        mean_d_over_r_q03=float(sh[:, 2].mean()), n_eval=tot))
    return out


# ------------------------------ 조건 나열 ------------------------------
def data_configs():
    for q in Q_TRAIN:
        if q >= 1.0:
            yield 1.0, "full"
        else:
            yield q, "core"
            yield q, "rand"


CONDS = [dict(q_train=q, data_mode=dm, center_lambda=lam, seed=s)
         for q, dm in data_configs() for lam in LAMBDAS for s in SEEDS]


def stem(cd):
    return (f"ct_q{cd['q_train']:g}_{cd['data_mode']}_lam{cd['center_lambda']:g}"
            f"_seed{cd['seed']}_steps{MAX_STEPS}")


rows, done = [], set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    rows = prev.to_dict("records")
    done = {(r["q_train"], r["data_mode"], r["center_lambda"], r["seed"], r["model"], str(r["trunc_q"]))
            for r in rows}
    log(f"[RESUME] 기존 {len(rows)} 행")

log(f"[PLAN] 학습 조건 {len(CONDS)} 개 × 모델 2 (DDPM/RF) × trunc {len(TRUNC_Q_EVAL)} 점")

for i, cd in enumerate(CONDS, 1):
    st = stem(cd)
    ck_d, ck_r = f"{CKDIR}/{st}_ddpm_ema.pt", f"{CKDIR}/{st}_rf.pt"
    tag = (f"q={cd['q_train']:g} {cd['data_mode']:>4} λ={cd['center_lambda']:g} seed={cd['seed']}")

    if all((cd["q_train"], cd["data_mode"], cd["center_lambda"], cd["seed"], mn,
            ("없음" if q is None else str(q))) in done
           for mn in ("DDPM", "RF") for q in TRUNC_Q_EVAL):
        log(f"[{i:3d}/{len(CONDS)}] {tag} — 이미 완료, 건너뜀")
        continue

    idx = build_subset(cd["q_train"], cd["data_mode"], cd["seed"])
    if os.path.exists(ck_d) and os.path.exists(ck_r):
        train_sec, n_train = np.nan, len(idx)
        log(f"[{i:3d}/{len(CONDS)}] {tag} — 체크포인트 재사용 (n={n_train})")
    elif A.no_train:
        log(f"[{i:3d}/{len(CONDS)}] {tag} — 체크포인트 없음, --no-train 이라 건너뜀")
        continue
    else:
        log(f"[{i:3d}/{len(CONDS)}] {tag} n_train={len(idx)} 학습 시작 ...")
        train_sec, n_train = train(idx, cd["center_lambda"], cd["seed"], ck_d, ck_r)
        log(f"          학습 {train_sec:.0f}s")

    for mname, ck, kind in (("DDPM", ck_d, "ddpm"), ("RF", ck_r, "rf")):
        for r in evaluate_model(ck, kind, cd["seed"]):
            r.update(cd); r["model"] = mname; r["n_train"] = n_train
            r["train_seconds"] = train_sec; r["max_steps"] = MAX_STEPS
            rows.append(r)
        pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
        sub = [r for r in rows[-len(TRUNC_Q_EVAL):]]
        log("          " + mname + " | " + "  ".join(
            f"q={r['trunc_q']}: acc={r['accuracy']:.1f} cov={r['coverage']:.3f}" for r in sub))

log(f"\n저장: {OUT}")
d = pd.DataFrame(rows)
piv = (d[d.trunc_q == "없음"]
       .groupby(["model", "center_lambda", "data_mode", "q_train"])[["accuracy", "coverage"]]
       .agg(["mean", "std"]).round(2))
log("\n=== truncation 없이 (핵심 비교: core vs rand) ===")
log(piv.to_string())
