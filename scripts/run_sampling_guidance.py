#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""실험 2 — 샘플링 시점 소프트 가이던스 vs 사후 truncation.

문제
----
사후 truncation 은 "생성이 좋아졌다"가 아니라 "결과를 손으로 고쳤다"이다.
게다가 반경 밖 점을 전부 정확히 r_q 위에 얹으므로 원 경계에 인위적인 shell
(질량 링) 이 생긴다 — 실제 데이터에는 없는 구조다.

가설
----
같은 반경 제약을 **마지막에 한 번 하드 클립** 하는 대신
**샘플링 매 스텝마다 소프트하게** 걸면, denoising 궤적이 코어로 자연스럽게
수렴해 shell 이 생기지 않고, 따라서 같은 다양성에서 정확도가 더 높다.
= 정확도-다양성 곡선 자체가 올라간다.

핵심 설계 — 사후 truncation 이 이 실험의 특수 케이스가 되게 만든다
------------------------------------------------------------
    pull(z, q, s) = z - s * max(0, ||z-c|| - r_q) * (z-c)/||z-c||

    s=1 을 마지막 한 번만 → 정확히 기존 truncate() 와 동일
    s<1 을 매 스텝        → 소프트 가이던스

    따라서 mode="posthoc" 행은 final_eval.csv 의 truncation 결과를
    같은 시드·같은 코드 경로로 재현한 **짝지어진 기준선**이다.

새로 재는 지표 (메커니즘 증거)
    shell_frac   : |d/r - 1| < 0.02 인 생성점 비율 → 경계 링의 크기
    outside_frac : d > 1.02*r 비율
    mean_d_over_r: 평균 정규화 거리

재학습이 전혀 필요 없다 (기존 bvu_* 체크포인트 사용).

  python3 run_sampling_guidance.py
  N_ACC=30 N_DIV=100 MODELS=RF6 python3 run_sampling_guidance.py   # 빠른 확인
"""
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
import umap  # noqa: F401  (joblib 역직렬화에 필요)
from sklearn.neighbors import NearestNeighbors

import run_baseline_vs_umap as B   # CondMLP / UMAPDecoder / judge / abar / T / device

ROOT, SAVE, RESULT = B.ROOT, B.SAVE, B.RESULT
device = B.device
OUT = os.environ.get("OUT_CSV", f"{RESULT}/sampling_guidance.csv")

N_ACC = int(os.environ.get("N_ACC", 100))     # digit 당 정확도용
N_DIV = int(os.environ.get("N_DIV", 300))     # digit 당 다양성용
SEED = int(os.environ.get("SEED", 0))

# 조건 축 -----------------------------------------------------------------
Q_LIST = [0.5, 0.3, 0.2, 0.1]
S_LIST = [float(x) for x in os.environ.get("S_LIST", "0.25,0.5,0.75,1.0").split(",")]
SCHEDULES = os.environ.get("SCHEDULES", "const,ramp").split(",")
# 가이던스를 언제 끄는가 (진행률). 1.0 = 끝까지.
#
# 왜 필요한가 — 1차 결과에서 RF 는 사후 truncation 과 완전히 겹쳤다. 원인은
# 방법이 아니라 마지막 스텝이었다:
#   DDPM 의 마지막 스텝은 z = √ā₀·z₀ + √(1-ā₀)·ε 이고 √(1-ā₀)=0.025 라
#     이 노이즈가 경계 링을 문질러 없앤다 → shell 이 사라진다.
#   RF 의 마지막 스텝은 t=1 이라 x1_hat = z 가 되어 당김이 '정확한 하드 클립'
#     이 되고, 그 뒤에 노이즈가 없다 → 사후 truncation 과 수학적으로 동일해진다.
# 그래서 끝나기 전에 가이던스를 끄고 모델 자신의 동역학이 마무리하게 둔다.
GSTOP = [float(x) for x in os.environ.get("GSTOP", "1.0,0.9,0.75").split(",")]

ALL_MODELS = {
    # key: (label, checkpoint, sampler kind, center_lambda)
    "RF6":    ("잠재 RF λ=6",   "bvu_latent_cg6_rf.pt",       "rf",   6),
    "RF0":    ("잠재 RF λ=0",   "bvu_latent_rf.pt",           "rf",   0),
    "DDPM6":  ("잠재 DDPM λ=6", "bvu_latent_cg6_ddpm_ema.pt", "ddpm", 6),
    "DDPM0":  ("잠재 DDPM λ=0", "bvu_latent_ddpm_ema.pt",     "ddpm", 0),
}
WANT = os.environ.get("MODELS", "RF6,RF0,DDPM6,DDPM0").split(",")
MODELS = {k: v for k, v in ALL_MODELS.items() if k in WANT}


def log(m):
    print(m, flush=True)


# ------------------------------ 자원 로드 ------------------------------
log("[LOAD] UMAP / latent 통계 / 디코더 ...")
t0 = time.time()
umap_model = joblib.load(f"{SAVE}/umap_model.joblib")
z_mu, z_std = np.load(f"{SAVE}/z_mu.npy"), np.load(f"{SAVE}/z_std.npy")
Z_train, y_train = np.load(f"{SAVE}/Z_train.npy"), np.load(f"{SAVE}/y_train.npy")
Z_w = (Z_train - z_mu) / z_std

# 클래스 중심·분위 반경 — 전체 학습 데이터 기준으로 고정한다.
# (평가 기준이 조건에 따라 움직이면 자기 채점이 된다)
CENTERS, RADII = {}, {}
for d in range(10):
    pts = Z_w[y_train == d]
    c = pts.mean(0)
    dist = np.linalg.norm(pts - c, axis=1)
    CENTERS[d] = c
    RADII[d] = {q: float(np.quantile(dist, q)) for q in Q_LIST}
centers_t = torch.tensor(np.stack([CENTERS[d] for d in range(10)]),
                         dtype=torch.float32, device=device)

dec = B.UMAPDecoder().to(device)
dec.load_state_dict(torch.load(f"{SAVE}/UMAPDecoder_v2_kl_wkl0p05.pt", map_location=device))
dec.eval()
umap_model.transform(np.zeros((2, 784), dtype=np.float32))   # numba JIT 예열
log(f"[LOAD] 완료 {time.time()-t0:.0f}s | device={device}")


# ------------------------------ 가이던스 ------------------------------
def pull(z, digit, q, s):
    """반경 r_q 밖으로 나간 만큼의 s 배만 안쪽으로 민다.

    s=1 이면 정확히 하드 클리핑(기존 truncate)과 같고, s<1 이면 그 일부만 간다.
    반경 안쪽 점은 excess=0 이라 전혀 건드리지 않는다.
    """
    if q is None or s <= 0:
        return z
    c, r = centers_t[digit], RADII[digit][q]
    diff = z - c
    d = torch.norm(diff, dim=1, keepdim=True).clamp_min(1e-9)
    excess = (d - r).clamp_min(0.0)
    return z - s * excess * (diff / d)


def s_at(i, n, s, sched, gstop=1.0):
    """스텝별 가이던스 세기. 학습 쪽 lambda_warmup 과 같은 논리 —
    초반 z0_hat 은 아직 무의미하므로 강하게 당기면 분포 형성을 방해한다.
    gstop 진행률을 넘으면 손을 떼고 모델 자신의 동역학이 마무리하게 둔다."""
    if (i + 1) / n > gstop:
        return 0.0
    if sched == "const":
        return s
    if sched == "ramp":                      # 후반으로 갈수록 강해진다
        return s * (i + 1) / n
    raise ValueError(sched)


@torch.no_grad()
def sample_ddpm(model, y, digit, q, s, sched, gstop=1.0, steps=B.DDIM_STEPS):
    z = torch.randn(y.size(0), 2, device=device)
    idx = torch.linspace(B.T - 1, 0, steps, device=device).long()
    n = len(idx) - 1
    for i in range(n):
        ti, tj = idx[i].item(), idx[i + 1].item()
        eps = model(z, torch.full((y.size(0),), ti / (B.T - 1), device=device), y)
        a_t, a_s = B.abar[ti], B.abar[tj]
        z0 = (z - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        z0 = pull(z0, digit, q, s_at(i, n, s, sched, gstop))   # 목적지 추정을 민다
        z = torch.sqrt(a_s) * z0 + torch.sqrt(1 - a_s) * eps
    return z


@torch.no_grad()
def sample_rf(model, y, digit, q, s, sched, gstop=1.0, nfe=B.RF_NFE):
    """Heun step 후, 이미 계산된 k2 로 목적지 x1_hat 을 추정해 민다.
    목적지에 준 변위를 현재 상태에 그대로 적용하므로 추가 NFE 가 없다."""
    z = torch.randn(y.size(0), 2, device=device)
    dt = 1.0 / nfe
    for i in range(nfe):
        t_now = i * dt
        k1 = model(z, torch.full((y.size(0),), t_now, device=device), y)
        k2 = model(z + dt * k1, torch.full((y.size(0),), t_now + dt, device=device), y)
        z = z + 0.5 * dt * (k1 + k2)
        t_new = t_now + dt
        x1 = z + (1.0 - t_new) * k2                       # t_new=1 이면 x1=z
        z = z + (pull(x1, digit, q, s_at(i, nfe, s, sched, gstop)) - x1)
    return z


@torch.no_grad()
def sample_plain(model, kind, y):
    return (B.rf_latent if kind == "rf" else B.ddim_latent)(model, y)


# ------------------------------ 지표 ------------------------------
def shell_stats(z, digit, q):
    """경계 링(shell) 의 크기. 사후 클리핑이면 밖에 있던 점이 전부 d/r=1 에 얹힌다."""
    if q is None:
        return np.nan, np.nan, np.nan
    r = RADII[digit][q]
    d = torch.norm(z - centers_t[digit], dim=1).cpu().numpy() / r
    return (float(np.mean(np.abs(d - 1.0) < 0.02)),
            float(np.mean(d > 1.02)),
            float(d.mean()))


@torch.no_grad()
def images_to_latent(x01):
    """이미지 → UMAP 잠재 (whitened). final_eval.py 와 동일 경로 — 비교 가능성 유지."""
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


def eval_condition(model, kind, q, mode, s, sched, gstop=1.0):
    """digit 별로 같은 시드에서 뽑아 짝지어 비교한다.

    발산(NaN/Inf) 은 버려도 되는 예외가 아니라 결과다 — 매 스텝 강하게 당기면
    궤적이 모델의 학습 분포 밖으로 밀려나고, center guidance 없이 학습된 MLP 는
    그 영역에서 폭발한다 (λ=0, s=1.0 const 에서 |eps| ~ 1e19 실측).
    그래서 죽이지 않고 diverged_frac 으로 기록한 뒤 남은 샘플로만 지표를 잰다.
    """
    c = w = u = 0
    divs, shells, n_div_bad = [], [], 0
    n = max(N_ACC, N_DIV)
    t_gen, n_acc_tot, n_bad = 0.0, 0, 0
    for digit in range(10):
        torch.manual_seed(SEED + digit)          # 조건 간 동일 노이즈 → paired
        ys = torch.full((n,), digit, device=device, dtype=torch.long)
        torch.cuda.synchronize(); t0 = time.time()
        if mode == "none":
            z = sample_plain(model, kind, ys)
        elif mode == "posthoc":
            z = pull(sample_plain(model, kind, ys), digit, q, 1.0)
        elif mode == "guided":
            z = (sample_rf if kind == "rf" else sample_ddpm)(model, ys, digit, q, s, sched, gstop)
        else:
            raise ValueError(mode)
        torch.cuda.synchronize(); t_gen += time.time() - t0

        ok = torch.isfinite(z).all(dim=1)
        n_bad += int((~ok).sum().item())
        z = z[ok]
        if z.size(0) < 10:                       # 사실상 전멸 — 지표를 낼 수 없다
            continue
        shells.append(shell_stats(z, digit, q))
        x01 = dec(z)
        n_a = min(N_ACC, x01.size(0))
        cc, ww, uu = B.judge(x01[:n_a], ys[:n_a])
        c += cc; w += ww; u += uu; n_acc_tot += n_a
        zl = images_to_latent(x01[:N_DIV])
        fin = np.isfinite(zl).all(axis=1)
        if fin.sum() >= 10:
            divs.append(diversity(zl[fin], digit))
        else:
            n_div_bad += 1

    if n_acc_tot == 0 or not divs:
        return dict(accuracy=np.nan, wrong_rate=np.nan, unknown_rate=np.nan,
                    cov_area_ratio=np.nan, coverage=np.nan, shell_frac=np.nan,
                    outside_frac=np.nan, mean_d_over_r=np.nan,
                    diverged_frac=1.0, gen_sec_per1000=round(t_gen / (n * 10) * 1000, 3),
                    n_eval=0)
    sh = np.array(shells, dtype=float)
    return dict(accuracy=c / n_acc_tot * 100, wrong_rate=w / n_acc_tot * 100,
                unknown_rate=u / n_acc_tot * 100,
                cov_area_ratio=float(np.mean([d[0] for d in divs])),
                coverage=float(np.mean([d[1] for d in divs])),
                shell_frac=float(np.nanmean(sh[:, 0])) if q is not None else np.nan,
                outside_frac=float(np.nanmean(sh[:, 1])) if q is not None else np.nan,
                mean_d_over_r=float(np.nanmean(sh[:, 2])) if q is not None else np.nan,
                diverged_frac=n_bad / (n * 10),
                gen_sec_per1000=round(t_gen / (n * 10) * 1000, 3), n_eval=n_acc_tot)


# ------------------------------ 조건 나열 ------------------------------
def conditions():
    for key, (label, ck, kind, lam) in MODELS.items():
        yield dict(mkey=key, label=label, ck=ck, kind=kind, center_lambda=lam,
                   trunc_q=np.nan, mode="none", s=np.nan, sched="-", gstop=1.0)
        for q in Q_LIST:
            yield dict(mkey=key, label=label, ck=ck, kind=kind, center_lambda=lam,
                       trunc_q=q, mode="posthoc", s=1.0, sched="-", gstop=1.0)
            for sched in SCHEDULES:
                for s in S_LIST:
                    for gs in GSTOP:
                        yield dict(mkey=key, label=label, ck=ck, kind=kind,
                                   center_lambda=lam, trunc_q=q, mode="guided",
                                   s=s, sched=sched, gstop=gs)


def key_of(cd):
    return (cd["mkey"], "nan" if pd.isna(cd["trunc_q"]) else f"{cd['trunc_q']:g}",
            cd["mode"], "nan" if pd.isna(cd["s"]) else f"{cd['s']:g}", cd["sched"],
            f"{float(cd.get('gstop', 1.0)):g}")


rows, done = [], set()
if os.path.exists(OUT):                      # 재시작 가능 — 이미 잰 조건은 건너뛴다
    prev = pd.read_csv(OUT)
    if "gstop" not in prev.columns:          # gstop 축 도입 이전 결과 = 끝까지 걸었던 것
        prev["gstop"] = 1.0
    rows = prev.to_dict("records")
    done = {key_of(r) for r in rows}
    log(f"[RESUME] 기존 {len(done)} 조건 건너뜀")

conds = list(conditions())
log(f"[PLAN] 총 {len(conds)} 조건 (남은 {len([c for c in conds if key_of(c) not in done])})")

loaded, model = None, None
for i, cd in enumerate(conds, 1):
    if key_of(cd) in done:
        continue
    if loaded != cd["ck"]:
        model = B.CondMLP().to(device)
        model.load_state_dict(torch.load(f"{SAVE}/{cd['ck']}", map_location=device))
        model.eval()
        loaded = cd["ck"]
        log(f"\n=== {cd['label']} ({cd['ck']}) ===")

    t0 = time.time()
    r = eval_condition(model, cd["kind"], (None if pd.isna(cd["trunc_q"]) else cd["trunc_q"]),
                       cd["mode"], cd["s"], cd["sched"], cd["gstop"])
    r.update({k: cd[k] for k in ("mkey", "label", "kind", "center_lambda",
                                 "trunc_q", "mode", "s", "sched", "gstop")})
    r["seconds"] = round(time.time() - t0, 1)
    rows.append(r)
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    log(f"  [{i:3d}/{len(conds)}] q={str(cd['trunc_q']):>4} {cd['mode']:>7}"
        f" s={str(cd['s']):>4} {cd['sched']:>5} g={cd['gstop']:g} | acc={r['accuracy']:5.1f}%"
        f" cov={r['coverage']:.3f} shell={r['shell_frac'] if pd.isna(r['shell_frac']) else round(r['shell_frac'],3)}"
        f" out={r['outside_frac'] if pd.isna(r['outside_frac']) else round(r['outside_frac'],3)}"
        f" div={r['diverged_frac']:.3f} ({r['seconds']:.0f}s)")

log(f"\n저장: {OUT}")
d = pd.DataFrame(rows)
log(d[["label", "trunc_q", "mode", "s", "sched", "gstop", "accuracy", "coverage",
       "shell_frac", "outside_frac"]].round(3).to_string(index=False))
