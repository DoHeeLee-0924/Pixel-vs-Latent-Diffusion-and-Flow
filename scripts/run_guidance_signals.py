#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""(가) 가이던스를 center 에서 떼어낸다 — gstop 발견이 신호와 무관한가?

왜 이걸 하는가
--------------
2026-08-14 회의와 이어진 검증에서 밝혀진 것:
  · 코어 학습은 무학습 복원추출(real_core)에 지배당했다 → 기여로 못 쓴다
  · 반경 제약이 잘 듣는 이유는 MNIST+UMAP-2D 에서 '중심거리'와 '클래스 소속'이
    거의 같은 변수이기 때문이다 (실측: d/r90 0~0.25 에서 99.8%, 1.5~ 에서 0.6%)
  · 그러므로 '중심+반경'에 의존하는 주장은 복잡한 데이터로 못 간다

그런데 실험 2 에서 검증된 것은 반경이 아니라 **스케줄**이었다.
  1. 목적지 추정을 매 스텝 미는 것과 마지막에 한 번 미는 것의 결과가 다르다
  2. 끝나기 전에 손을 떼면(gstop<1) 남은 스텝이 아티팩트를 지운다 (shell 62.6%→0.7%)
  3. 마지막에 한 번 미는 것은 반드시 흔적을 남긴다 (경로의 14.5% 를 점프)

이 셋이 **미는 방향과 무관하게** 성립하면, 기여는 'center guidance' 가 아니라
'guidance 스케줄과 아티팩트' 가 되고 이건 데이터 복잡도와 무관하다.

교체할 신호 (전부 같은 pull 인터페이스, 방향만 다르다)
    radius     : 기존 — 클래스 중심에서 반경 밖으로 나간 만큼 (대조군)
    classifier : ∇_z log p(y | decode(z))  — 전형적 classifier guidance.
                 중심도 반경도 안 쓴다. 분류기만 있으면 된다.
    density    : ∇_z log p(z | y)  — 클래스별 KDE 의 로그밀도 상승 방향.
                 다봉 분포도 그대로 따라간다 (중심 하나를 가정하지 않는다)
    knn        : 그 클래스의 가장 가까운 실제 latent 쪽으로. 비모수·무가정.

각 신호마다 세 가지 적용 방식을 같은 시드로 짝지어 비교한다
    posthoc      : 샘플링이 끝난 뒤 마지막 z 에만 K 번 적용 (사후처리)
    guided g=1.0 : 매 스텝, 끝까지
    guided g<1.0 : 매 스텝, 진행률 g 에서 손 뗌

신호에 무관한 아티팩트 지표
    last_jump_frac : 마지막 한 스텝 이동량 / 전체 경로 길이  ← 사후처리성
    nn_ratio       : 생성끼리 최근접거리 / 실제끼리 최근접거리
                     1 보다 훨씬 작으면 특정 지점에 뭉쳤다는 뜻 (shell 의 일반화)

  python3 run_guidance_signals.py
  SIGNALS=classifier,density N_ACC=50 python3 run_guidance_signals.py   # 빠르게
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
OUT = os.environ.get("OUT_CSV", f"{RESULT}/guidance_signals.csv")

N_ACC = int(os.environ.get("N_ACC", 100))
N_DIV = int(os.environ.get("N_DIV", 300))
N_PATH = int(os.environ.get("N_PATH", 64))     # 경로 지표용 (메모리 때문에 따로)
SEED = 0

SIGNALS = os.environ.get("SIGNALS", "radius,classifier,density,knn").split(",")
GSTOP = [float(x) for x in os.environ.get("GSTOP", "1.0,0.9,0.75,0.5").split(",")]
# 신호마다 자연스러운 스케일이 달라 공통 s 를 쓸 수 없다. 신호별로 sweep 폭을 준다.
# s = 한 스텝에 r_q 의 몇 배까지 움직이는가. step_of() 가 크기를 상한으로 잡아주므로
# 모든 신호에서 같은 뜻이며, 따로 튜닝할 필요가 없다.
S_LIST = [float(x) for x in os.environ.get("S_LIST", "0.02,0.05,0.15,0.5").split(",")]
Q_REF = 0.3          # radius 신호가 쓰는 분위수 + shell 측정 기준
MODELS = {
    "DDPM0": ("잠재 DDPM λ=0", "bvu_latent_ddpm_ema.pt", "ddpm"),
    "RF0":   ("잠재 RF λ=0",   "bvu_latent_rf.pt",       "rf"),
}
WANT = os.environ.get("MODELS", "DDPM0,RF0").split(",")
MODELS = {k: v for k, v in MODELS.items() if k in WANT}


def log(m):
    print(m, flush=True)


# ------------------------------ 자원 ------------------------------
log("[LOAD] UMAP / latent / 디코더 ...")
t0 = time.time()
umap_model = joblib.load(f"{SAVE}/umap_model.joblib")
z_mu, z_std = np.load(f"{SAVE}/z_mu.npy"), np.load(f"{SAVE}/z_std.npy")
Z_train, y_train = np.load(f"{SAVE}/Z_train.npy"), np.load(f"{SAVE}/y_train.npy")
Z_w = ((Z_train - z_mu) / z_std).astype(np.float32)

CENTERS, RADII, BW = {}, {}, {}
REAL_T = {}
for d in range(10):
    pts = Z_w[y_train == d]
    c = pts.mean(0)
    CENTERS[d] = c
    RADII[d] = {q: float(np.quantile(np.linalg.norm(pts - c, axis=1), q))
                for q in (0.1, 0.2, 0.3, 0.5, 0.9)}
    # KDE 대역폭 — Scott's rule (d=2). 공분산까지 반영해 등방 가정을 피한다.
    BW[d] = np.cov(pts.T) * len(pts) ** (-1.0 / 3.0)
    sub = pts if len(pts) <= 2000 else pts[np.random.default_rng(0).choice(len(pts), 2000, replace=False)]
    REAL_T[d] = torch.tensor(sub, dtype=torch.float32, device=device)
centers_t = torch.tensor(np.stack([CENTERS[d] for d in range(10)]),
                         dtype=torch.float32, device=device)
prec_t = {d: torch.tensor(np.linalg.inv(BW[d]), dtype=torch.float32, device=device)
          for d in range(10)}

dec = B.UMAPDecoder().to(device)
dec.load_state_dict(torch.load(f"{SAVE}/UMAPDecoder_v2_kl_wkl0p05.pt", map_location=device))
dec.eval()
umap_model.transform(np.zeros((2, 784), dtype=np.float32))
log(f"[LOAD] 완료 {time.time()-t0:.0f}s")


# ------------------------------ 신호 ------------------------------
def dir_radius(z, digit, q=Q_REF):
    """반경 밖으로 나간 만큼의 변위. (기존 방식 — 대조군)"""
    c, r = centers_t[digit], RADII[digit][q]
    diff = z - c
    d = torch.norm(diff, dim=1, keepdim=True).clamp_min(1e-9)
    return -(d - r).clamp_min(0.0) * (diff / d)


def dir_classifier(z, digit):
    """∇_z log p(y=digit | decode(z)). 중심도 반경도 쓰지 않는다."""
    with torch.enable_grad():
        zz = z.detach().requires_grad_(True)
        logp = torch.log_softmax(B.clf(dec(zz).view(-1, 1, 28, 28)), dim=1)[:, digit].sum()
        g = torch.autograd.grad(logp, zz)[0]
    return g.detach()


def dir_density(z, digit):
    """∇_z log p(z | y) — 클래스별 가우시안 KDE. 중심 하나를 가정하지 않아
    다봉 분포도 그대로 따라간다.

    3항 einsum 은 cuBLAS 에서 깨져서(CUBLAS_STATUS_INVALID_VALUE) 평범한
    matmul 로 푼다. 수식은 같다:  ∇log p = −P · Σ_m w_m (z − x_m)
    """
    R, P = REAL_T[digit], prec_t[digit]
    diff = z[:, None, :] - R[None, :, :]                 # [B, M, 2]
    m = ((diff @ P) * diff).sum(-1)                      # [B, M] 마할라노비스 제곱
    w = torch.softmax(-0.5 * m, dim=1)                   # 커널 가중치
    wd = (w.unsqueeze(-1) * diff).sum(1)                 # [B, 2]
    return -(wd @ P)


def dir_knn(z, digit):
    """그 클래스의 가장 가까운 실제 latent 방향. 비모수·무가정."""
    R = REAL_T[digit]
    d2 = torch.cdist(z, R)
    return R[d2.argmin(dim=1)] - z


DIRS = {"radius": dir_radius, "classifier": dir_classifier,
        "density": dir_density, "knn": dir_knn}


def step_of(signal, z, digit, s):
    """한 스텝의 실제 변위. 방향은 신호가 정하고, **크기는 s·r_q 로 상한**을 둔다.

    신호마다 자연스러운 스케일이 100 배 넘게 다르다 (실측: density 의 KDE
    gradient 는 |∇| ~ 88 로, radius 의 excess ~ 0.16 보다 500 배 크다).
    신호별로 s 를 따로 튜닝하면 '스케줄 효과' 와 '스케일 효과' 가 섞여
    비교가 성립하지 않는다. 그래서 s 를 **r_q 의 몇 배까지 움직이는가** 로
    통일한다. 이러면 s 가 모든 신호에서 같은 뜻이 된다.
    (radius 는 excess 가 상한보다 작으면 원래대로 excess 만큼만 움직인다)
    """
    v = DIRS[signal](z, digit)
    cap = s * RADII[digit][Q_REF]
    n = v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return v * torch.clamp(cap / n, max=1.0)


def s_at(i, n, s, gstop):
    return 0.0 if (i + 1) / n > gstop else s


# ------------------------------ 샘플러 (경로 옵션) ------------------------------
@torch.no_grad()
def sample(model, kind, y, digit, signal, s, gstop, mode, keep_path=False):
    """mode: 'none' | 'posthoc' | 'guided'
    posthoc 은 평범하게 샘플링한 뒤 마지막 z 에만 K 번 적용한다 —
    '사후처리' 의 신호 일반화판이다."""
    n_b = y.size(0)
    path = []
    n_applied = 0

    if kind == "ddpm":
        z = torch.randn(n_b, 2, device=device)
        idx = torch.linspace(B.T - 1, 0, B.DDIM_STEPS, device=device).long()
        n = len(idx) - 1
        if keep_path:
            path.append(z.clone())
        for i in range(n):
            ti, tj = idx[i].item(), idx[i + 1].item()
            eps = model(z, torch.full((n_b,), ti / (B.T - 1), device=device), y)
            a_t, a_s = B.abar[ti], B.abar[tj]
            z0 = (z - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
            if mode == "guided":
                si = s_at(i, n, s, gstop)
                if si > 0:
                    z0 = z0 + step_of(signal, z0, digit, si)
                    n_applied += 1
            z = torch.sqrt(a_s) * z0 + torch.sqrt(1 - a_s) * eps
            if keep_path:
                path.append(z.clone())
    else:
        z = torch.randn(n_b, 2, device=device)
        nfe = B.RF_NFE
        dt = 1.0 / nfe
        if keep_path:
            path.append(z.clone())
        for i in range(nfe):
            t_now = i * dt
            k1 = model(z, torch.full((n_b,), t_now, device=device), y)
            k2 = model(z + dt * k1, torch.full((n_b,), t_now + dt, device=device), y)
            z = z + 0.5 * dt * (k1 + k2)
            if mode == "guided":
                si = s_at(i, nfe, s, gstop)
                if si > 0:
                    x1 = z + (1.0 - (t_now + dt)) * k2
                    z = z + step_of(signal, x1, digit, si)
                    n_applied += 1
            if keep_path:
                path.append(z.clone())

    if mode == "posthoc":
        # ★ guided 와 '가이던스 총량'을 맞춘다 — 같은 스텝을 같은 횟수만큼,
        #   다만 전부 마지막에 몰아서 적용한다. 이러면 두 방식의 차이가
        #   '총량'이 아니라 '언제 걸었는가' 하나로 좁혀진다.
        K = (B.DDIM_STEPS - 1) if kind == "ddpm" else B.RF_NFE
        for _ in range(K):
            z = z + step_of(signal, z, digit, s)
            if keep_path:
                path.append(z.clone())
        n_applied = K
    return (z, torch.stack(path)) if keep_path else (z, None)


# ------------------------------ 지표 ------------------------------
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


def pileup(z_np, digit):
    """신호에 무관한 간격 지표. 생성끼리 최근접거리 / 실제끼리 최근접거리.

      < 1 : 특정 지점에 뭉쳤다 (shell 의 일반화)
      ≈ 1 : 실제 분포와 비슷한 간격
      » 1 : 밖으로 흩어졌다 / 발산 (adversarial 방향으로 밀린 경우)

    ★ 실제 쪽 표본 수를 생성 쪽과 반드시 맞춘다. 2D 에서 최근접거리는
    n^(-1/2) 로 줄어들어, 표본 수가 다르면 배율이 통째로 어긋난다.
    (실측: 300 vs 2000 이면 그것만으로 2.58 배가 뜬다)
    """
    real = Z_w[y_train == digit]
    n = len(z_np)
    if n < 5 or len(real) < 5:
        return np.nan
    sub = real[np.random.default_rng(0).choice(len(real), min(n, len(real)), replace=False)]
    d_rr, _ = NearestNeighbors(n_neighbors=2).fit(sub).kneighbors(sub)
    d_gg, _ = NearestNeighbors(n_neighbors=2).fit(z_np).kneighbors(z_np)
    return float(np.median(d_gg[:, 1]) / max(np.median(d_rr[:, 1]), 1e-12))


def shell_frac(z_np, digit, q=Q_REF):
    r = RADII[digit][q]
    d = np.linalg.norm(z_np - CENTERS[digit], axis=1) / r
    return float(np.mean(np.abs(d - 1.0) < 0.02))


def eval_cond(model, kind, signal, s, gstop, mode):
    c = w = u = 0
    divs, pil, sh, jump = [], [], [], []
    n = max(N_ACC, N_DIV)
    n_bad = 0
    for digit in range(10):
        torch.manual_seed(SEED + digit)
        ys = torch.full((n,), digit, device=device, dtype=torch.long)
        z, _ = sample(model, kind, ys, digit, signal, s, gstop, mode)
        ok = torch.isfinite(z).all(dim=1)
        n_bad += int((~ok).sum())
        z = z[ok]
        if z.size(0) < 10:
            continue
        z_np = z.cpu().numpy()
        sh.append(shell_frac(z_np, digit))
        pil.append(pileup(z_np, digit))

        x01 = dec(z)
        n_a = min(N_ACC, x01.size(0))
        cc, ww, uu = B.judge(x01[:n_a], ys[:n_a])
        c += cc; w += ww; u += uu
        zl = images_to_latent(x01[:N_DIV])
        fin = np.isfinite(zl).all(axis=1)
        if fin.sum() >= 10:
            divs.append(diversity(zl[fin], digit))

        # 경로 지표는 표본을 줄여 따로 (메모리)
        torch.manual_seed(SEED + digit)
        ys2 = torch.full((N_PATH,), digit, device=device, dtype=torch.long)
        _, p = sample(model, kind, ys2, digit, signal, s, gstop, mode, keep_path=True)
        p = p.cpu().numpy()
        seg = np.linalg.norm(np.diff(p, axis=0), axis=2)
        L = seg.sum(0)
        if mode == "posthoc":       # 마지막에 몰아 적용한 K 스텝 전체가 '점프'다
            K_ = (B.DDIM_STEPS - 1) if kind == "ddpm" else B.RF_NFE
            jmp = seg[-K_:].sum(0)
        else:
            jmp = seg[-1]
        jump.append(float(np.mean(jmp / np.maximum(L, 1e-9))) * 100)

    tot = max(N_ACC * 10 - n_bad, 1)
    if not divs:
        return None
    return dict(signal=signal, mode=mode, s=s, gstop=gstop,
                accuracy=c / (N_ACC * 10) * 100, wrong_rate=w / (N_ACC * 10) * 100,
                unknown_rate=u / (N_ACC * 10) * 100,
                cov_area_ratio=float(np.mean([d[0] for d in divs])),
                coverage=float(np.mean([d[1] for d in divs])),
                shell_frac=float(np.mean(sh)), pileup_ratio=float(np.mean(pil)),
                last_jump_frac_pct=float(np.mean(jump)),
                diverged_frac=n_bad / (N_ACC * 10))


# ------------------------------ 조건 ------------------------------
def conditions():
    for mk, (label, ck, kind) in MODELS.items():
        yield dict(mkey=mk, label=label, ck=ck, kind=kind,
                   signal="-", mode="none", s=0.0, gstop=1.0)
        for sig in SIGNALS:
            for s in S_LIST:
                yield dict(mkey=mk, label=label, ck=ck, kind=kind,
                           signal=sig, mode="posthoc", s=s, gstop=1.0)
                for g in GSTOP:
                    yield dict(mkey=mk, label=label, ck=ck, kind=kind,
                               signal=sig, mode="guided", s=s, gstop=g)


def key_of(r):
    return (r["mkey"], r["signal"], r["mode"], f"{float(r['s']):g}", f"{float(r['gstop']):g}")


rows, done = [], set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT, encoding="utf-8-sig")
    rows = prev.to_dict("records")
    done = {key_of(r) for r in rows}
    log(f"[RESUME] 기존 {len(done)} 조건")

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
        log(f"\n=== {cd['label']} ===")
    t0 = time.time()
    r = eval_cond(model, cd["kind"], cd["signal"], cd["s"], cd["gstop"], cd["mode"])
    if r is None:
        log(f"  [{i:3d}/{len(conds)}] {cd['signal']:>10} {cd['mode']:>7} s={cd['s']:g} "
            f"g={cd['gstop']:g} | 전멸"); continue
    r.update({k: cd[k] for k in ("mkey", "label", "kind")})
    r["seconds"] = round(time.time() - t0, 1)
    rows.append(r)
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    log(f"  [{i:3d}/{len(conds)}] {cd['signal']:>10} {cd['mode']:>7} s={cd['s']:<6g} "
        f"g={cd['gstop']:g} | acc={r['accuracy']:5.1f}% cov={r['coverage']:.3f} "
        f"shell={r['shell_frac']:.3f} pileup={r['pileup_ratio']:.2f} "
        f"jump={r['last_jump_frac_pct']:5.1f}% ({r['seconds']:.0f}s)")

log(f"\n저장: {OUT}")
