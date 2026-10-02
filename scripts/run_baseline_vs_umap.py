#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""픽셀 baseline vs UMAP latent — 완전히 동일한 조건으로 시간/정확도 비교.

왜 필요한가
----------
지금까지 두 축의 수치를 그대로 비교할 수 없었다.
  baseline (archive/01.../2026.02.19_1CNN.ipynb): 10-class 분류기, unknown 없음,
      DDIM 50 step, 자체 학습한 분류기(98.94%)
  UMAP     (v2 실험):                             11-class 분류기, threshold 0.80,
      DDIM 150 step, clf_unknown.pt
'모르겠다'가 없는 쪽과 있는 쪽을 비교하고 있었다.

여기서는 **UMAP 쪽 조건으로 통일**한다 (분류기/threshold/스텝수/표본수 전부).
그리고 baseline 모델은 저장된 적이 없어(archive 노트북에 torch.save 0회)
같은 하이퍼파라미터로 재학습한 뒤 체크포인트를 남긴다.

측정 축
------
  · 학습: step 별 누적 학습 시간과 그 시점의 생성 정확도  → "정확도 도달 시간"
  · 생성: 1000장 생성에 걸리는 시간 (잠재 경로는 디코딩 포함)

  python3 run_baseline_vs_umap.py --which pixel     # 픽셀 baseline (~2시간)
  python3 run_baseline_vs_umap.py --which latent    # UMAP 잠재 (~15분)
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

ROOT = "/home/ldh3122/SCLAB_2026FW"
SAVE, RESULT = f"{ROOT}/saved_models", f"{ROOT}/experiment_results"
device = torch.device("cuda")

# ---------------- 평가 조건 (UMAP 기준으로 통일) ----------------
CLF_PATH = f"{SAVE}/clf_unknown.pt"
UNKNOWN_THRESHOLD = 0.80
DDIM_STEPS = 150
RF_NFE = 80
N_EVAL_PER_CLASS = 100          # 1000장
BATCH, LR = 256, 2e-4
EVAL_EVERY = 5000
T = 100


def log(m):
    print(m, flush=True)


# ============================ 공통 ============================
def sinusoidal_emb(t, dim=128):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device).float() / (half - 1))
    a = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)


def cosine_beta_schedule(T, s=0.008):
    x = torch.linspace(0, T, T + 1, device=device)
    ac = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    return (1 - (ac[1:] / ac[:-1])).clamp(1e-4, 0.999)


abar = torch.cumprod(1 - cosine_beta_schedule(T), dim=0)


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


clf = MNISTClassifierWithUnknown().to(device)
_ck = torch.load(CLF_PATH, map_location=device)
clf.load_state_dict(_ck["model_state_dict"] if isinstance(_ck, dict) and "model_state_dict" in _ck else _ck)
clf.eval()
[p.requires_grad_(False) for p in clf.parameters()]


@torch.no_grad()
def judge(x01, y):
    """UMAP 실험과 동일한 판정: 11-class, confidence < 0.80 이면 unknown."""
    prob = torch.softmax(clf(x01.view(-1, 1, 28, 28)), dim=1)
    conf, pred = prob[:, :10].max(dim=1)
    pred = torch.where(conf >= UNKNOWN_THRESHOLD, pred, torch.full_like(pred, 10))
    correct = (pred == y).sum().item()
    unknown = (pred == 10).sum().item()
    wrong = pred.numel() - correct - unknown
    return correct, wrong, unknown


# ======================= 픽셀 baseline =======================
class ResBlk(nn.Module):
    def __init__(self, ch, emb):
        super().__init__()
        self.gn1, self.c1 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.gn2, self.c2 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.emb = nn.Linear(emb, ch)

    def forward(self, x, e):
        h = self.c1(F.silu(self.gn1(x)))
        h = h + self.emb(F.silu(e))[:, :, None, None]
        return x + self.c2(F.silu(self.gn2(h)))


class CondUNet(nn.Module):
    """archive/01_2026-02~04_pca_ae/2026.02.19_1CNN.ipynb 와 동일 구조."""

    def __init__(self, base=64, emb_dim=128):
        super().__init__()
        self.emb_dim = emb_dim
        self.yemb = nn.Embedding(10, emb_dim)
        self.temb = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.inp = nn.Conv2d(1, base, 3, padding=1)
        self.rb1 = ResBlk(base, emb_dim)
        self.down1 = nn.Conv2d(base, base * 2, 4, 2, 1)
        self.rb2 = ResBlk(base * 2, emb_dim)
        self.down2 = nn.Conv2d(base * 2, base * 4, 4, 2, 1)
        self.rb3 = ResBlk(base * 4, emb_dim)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.rb4 = ResBlk(base * 2, emb_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.rb5 = ResBlk(base, emb_dim)
        self.out = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x, t, y):
        e = self.temb(sinusoidal_emb(t, self.emb_dim) + self.yemb(y))
        h1 = self.rb1(self.inp(x), e)
        h2 = self.rb2(self.down1(h1), e)
        h3 = self.rb3(self.down2(h2), e)
        u2 = self.rb4(self.up2(h3) + h2, e)
        u1 = self.rb5(self.up1(u2) + h1, e)
        return self.out(u1)


@torch.no_grad()
def ddim_pixel(model, y, steps=DDIM_STEPS):
    model.eval()
    x = torch.randn(y.size(0), 1, 28, 28, device=device)
    idx = torch.linspace(T - 1, 0, steps, device=device).long()
    for i in range(len(idx) - 1):
        ti, tj = idx[i].item(), idx[i + 1].item()
        eps = model(x, torch.full((y.size(0),), ti / (T - 1), device=device), y)
        a_t, a_s = abar[ti], abar[tj]
        x0 = (x - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        x = torch.sqrt(a_s) * x0 + torch.sqrt(1 - a_s) * eps
    return x


@torch.no_grad()
def rf_pixel(model, y, nfe=RF_NFE):
    model.eval()
    x = torch.randn(y.size(0), 1, 28, 28, device=device)
    dt = 1.0 / nfe
    for i in range(nfe):
        k1 = model(x, torch.full((y.size(0),), i * dt, device=device), y)
        k2 = model(x + dt * k1, torch.full((y.size(0),), (i + 1) * dt, device=device), y)
        x = x + 0.5 * dt * (k1 + k2)
    return x


# ======================= UMAP 잠재 =======================
class CondMLP(nn.Module):
    def __init__(self, k=2, emb=128, hidden=512):
        super().__init__()
        self.emb_dim = emb
        self.yemb = nn.Embedding(10, emb)
        self.temb = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.net = nn.Sequential(nn.Linear(k + emb, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, k))

    def forward(self, z, t, y):
        return self.net(torch.cat([z, self.temb(sinusoidal_emb(t, self.emb_dim) + self.yemb(y))], 1))


class FourierFeatures(nn.Module):
    def __init__(self, in_dim=2, n_freq=128, scale=8.0):
        super().__init__()
        self.register_buffer("B", torch.randn(in_dim, n_freq) * scale)

    def forward(self, z):
        p = 2 * math.pi * z @ self.B
        return torch.cat([torch.sin(p), torch.cos(p)], dim=-1)


class UMAPDecoder(nn.Module):
    def __init__(self, hidden=1024, layers=4):
        super().__init__()
        self.ff = FourierFeatures()
        l = [nn.Linear(256, hidden), nn.SiLU()]
        for _ in range(layers - 1):
            l += [nn.Linear(hidden, hidden), nn.SiLU()]
        l += [nn.Linear(hidden, 784)]
        self.net = nn.Sequential(*l)

    def forward(self, z):
        return torch.sigmoid(self.net(self.ff(z)))


# --- center guidance: run_long_center_ddpm_generalized_v2.py 와 동일 ---
def center_lambda_schedule(step, max_steps, final_lambda,
                           start_ratio=0.40, end_ratio=0.60,
                           final_ratio=0.90, warmup_base_ratio=0.20):
    p = step / max_steps
    base = final_lambda * warmup_base_ratio
    if p < start_ratio:
        return 0.0
    if p < end_ratio:
        u = (p - start_ratio) / (end_ratio - start_ratio)
        return base * (0.5 - 0.5 * math.cos(math.pi * u))
    if p < final_ratio:
        return base
    return final_lambda


def center_guidance_loss(z0_hat, y, centers_t, radii_t):
    """radius_norm 모드 — v2 의 기본값."""
    dist = torch.norm(z0_hat - centers_t[y], dim=1)
    return ((dist / radii_t[y].clamp_min(1e-6).view(-1)) ** 2).mean()


@torch.no_grad()
def ddim_latent(model, y, steps=DDIM_STEPS):
    model.eval()
    z = torch.randn(y.size(0), 2, device=device)
    idx = torch.linspace(T - 1, 0, steps, device=device).long()
    for i in range(len(idx) - 1):
        ti, tj = idx[i].item(), idx[i + 1].item()
        eps = model(z, torch.full((y.size(0),), ti / (T - 1), device=device), y)
        a_t, a_s = abar[ti], abar[tj]
        z0 = (z - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        z = torch.sqrt(a_s) * z0 + torch.sqrt(1 - a_s) * eps
    return z


@torch.no_grad()
def rf_latent(model, y, nfe=RF_NFE):
    model.eval()
    z = torch.randn(y.size(0), 2, device=device)
    dt = 1.0 / nfe
    for i in range(nfe):
        k1 = model(z, torch.full((y.size(0),), i * dt, device=device), y)
        k2 = model(z + dt * k1, torch.full((y.size(0),), (i + 1) * dt, device=device), y)
        z = z + 0.5 * dt * (k1 + k2)
    return z


# ============================ 평가 ============================
def evaluate(sample_fn, decode_fn=None, n_per_class=N_EVAL_PER_CLASS, batch=100):
    """생성 → (필요시 디코딩) → 판정. 생성/디코딩 시간을 나눠 잰다."""
    c = w = u = 0
    t_sample = t_decode = 0.0
    for digit in range(10):
        remain = n_per_class
        while remain > 0:
            b = min(batch, remain)
            y = torch.full((b,), digit, device=device, dtype=torch.long)
            torch.cuda.synchronize(); t0 = time.time()
            out = sample_fn(y)
            torch.cuda.synchronize(); t_sample += time.time() - t0
            if decode_fn is not None:
                torch.cuda.synchronize(); t0 = time.time()
                x01 = decode_fn(out)
                torch.cuda.synchronize(); t_decode += time.time() - t0
            else:
                x01 = (out.clamp(-1, 1) + 1) / 2
            cc, ww, uu = judge(x01, y)
            c += cc; w += ww; u += uu
            remain -= b
    n = n_per_class * 10
    return dict(accuracy=c / n * 100, wrong_rate=w / n * 100, unknown_rate=u / n * 100,
                sample_sec=round(t_sample, 3), decode_sec=round(t_decode, 3), n=n)


# ============================ 학습 루프 ============================
def run(which, max_steps, center_lambda=0.0, seed=0):
    """seed 를 받는다 — 속도 주장(시간 대비 정확도)이 단일 측정에 걸려 있었으므로
    반복 측정이 가능해야 한다. seed=0 이면 기존 파일명을 유지해 하위호환."""
    import random as _random
    _random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    rows = []
    tag = which if center_lambda <= 0 else f"{which}_cg{center_lambda:g}"
    sfx = "" if seed == 0 else f"_seed{seed}"
    out_csv = f"{RESULT}/baseline_vs_umap_{tag}{sfx}.csv"
    centers_t = radii_t = None

    if which == "pixel":
        tf = transforms.ToTensor()
        ds = datasets.MNIST(f"{ROOT}/data", train=True, download=False, transform=tf)
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                        pin_memory=True, drop_last=True)
        ddpm, rf = CondUNet().to(device), CondUNet().to(device)
        decode_fn = None
        log(f"[pixel] CondUNet base=64  파라미터 {sum(p.numel() for p in ddpm.parameters())/1e6:.2f}M")
    else:
        Zw = (np.load(f"{SAVE}/Z_train.npy") - np.load(f"{SAVE}/z_mu.npy")) / np.load(f"{SAVE}/z_std.npy")
        yt = np.load(f"{SAVE}/y_train.npy")
        ds = TensorDataset(torch.tensor(Zw, dtype=torch.float32), torch.tensor(yt, dtype=torch.long))
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0,
                        pin_memory=True, drop_last=True)
        ddpm, rf = CondMLP().to(device), CondMLP().to(device)
        dec = UMAPDecoder().to(device)
        dec.load_state_dict(torch.load(f"{SAVE}/UMAPDecoder_v2_kl_wkl0p05.pt", map_location=device))
        dec.eval()
        z_mu_t = torch.tensor(np.load(f"{SAVE}/z_mu.npy"), dtype=torch.float32, device=device)
        z_std_t = torch.tensor(np.load(f"{SAVE}/z_std.npy"), dtype=torch.float32, device=device)

        @torch.no_grad()
        def decode_fn(z_w):
            return dec(z_w)          # 학습된 디코더는 [0,1] 직접 출력

        log(f"[latent] CondMLP k=2  파라미터 {sum(p.numel() for p in ddpm.parameters())/1e6:.2f}M"
            f"  + 디코더 {sum(p.numel() for p in dec.parameters())/1e6:.2f}M")

        if center_lambda > 0:
            # 클래스 중심과 90% 분위 반경 (v2 와 동일 정의, whitened 좌표)
            cs, rs = [], []
            for d_ in range(10):
                pts = Zw[yt == d_]
                c = pts.mean(0)
                cs.append(c)
                rs.append(float(np.quantile(np.linalg.norm(pts - c, axis=1), 0.90)))
            centers_t = torch.tensor(np.stack(cs), dtype=torch.float32, device=device)
            radii_t = torch.tensor(np.array(rs), dtype=torch.float32, device=device)
            log(f"[latent] center guidance ON — radius_norm, final_lambda={center_lambda:g}")

    opt_d = torch.optim.AdamW(ddpm.parameters(), lr=LR, weight_decay=1e-4)
    opt_r = torch.optim.AdamW(rf.parameters(), lr=LR, weight_decay=1e-4)
    ema = EMA(ddpm, decay=0.999)
    # RF 에도 EMA. 원래는 DDPM 에만 있어서 RF 평가가 매 스텝 가중치 요동에
    # 그대로 노출됐다 (실측: 꼬리 표준편차 DDPM 0.63%p vs RF 3.53%p).
    # 잠재 경로의 최고 모델이 RF 라 이 누락이 주 비교를 왜곡했다.
    ema_r = EMA(rf, decay=0.999)

    it = iter(dl)
    step = 0
    t_ddpm = t_rf = 0.0
    while step < max_steps:
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl); x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if which == "pixel":
            x = x * 2 - 1
        B = x.size(0)

        # DDPM (eps 예측)
        torch.cuda.synchronize(); t0 = time.time()
        ti = torch.randint(0, T, (B,), device=device)
        eps = torch.randn_like(x)
        a = abar[ti].view(-1, *([1] * (x.dim() - 1)))
        xt = torch.sqrt(a) * x + torch.sqrt(1 - a) * eps
        eps_hat = ddpm(xt, ti.float() / (T - 1), y)
        loss_d = F.mse_loss(eps_hat, eps)
        if centers_t is not None:
            # z0_hat 을 복원해 중심으로 당긴다 (v2 와 동일)
            z0_hat = (xt - torch.sqrt(1 - a) * eps_hat) / torch.sqrt(a)
            lam = center_lambda_schedule(step + 1, max_steps, center_lambda)
            if lam > 0:
                loss_d = loss_d + lam * center_guidance_loss(z0_hat, y, centers_t, radii_t)
        opt_d.zero_grad(set_to_none=True); loss_d.backward()
        # center loss 값이 수백 단위라 클리핑이 없으면 gradient 가 모델을 파괴한다.
        # (v2 스크립트도 동일하게 max_norm=1.0 을 쓴다)
        torch.nn.utils.clip_grad_norm_(ddpm.parameters(), max_norm=1.0)
        opt_d.step(); ema.update(ddpm)
        torch.cuda.synchronize(); t_ddpm += time.time() - t0

        # RF (flow matching)
        torch.cuda.synchronize(); t0 = time.time()
        x0 = torch.randn_like(x)
        tt = torch.rand(B, device=device)
        tv = tt.view(-1, *([1] * (x.dim() - 1)))
        xt_r = (1 - tv) * x0 + tv * x
        v_hat = rf(xt_r, tt, y)
        loss_r = F.mse_loss(v_hat, x - x0)
        if centers_t is not None:
            # flow matching 의 목적지 추정:  x1_hat = xt + (1-t) * v_hat
            #   xt=(1-t)x0+t·x1, v=x1-x0 을 대입하면 정확히 x1 이 된다.
            #   DDPM 의 z0_hat 과 같은 역할이므로 동일한 center loss 를 걸 수 있다.
            x1_hat = xt_r + (1 - tv) * v_hat
            lam_r = center_lambda_schedule(step + 1, max_steps, center_lambda)
            if lam_r > 0:
                loss_r = loss_r + lam_r * center_guidance_loss(x1_hat, y, centers_t, radii_t)
        opt_r.zero_grad(set_to_none=True); loss_r.backward()
        torch.nn.utils.clip_grad_norm_(rf.parameters(), max_norm=1.0)
        opt_r.step(); ema_r.update(rf)
        torch.cuda.synchronize(); t_rf += time.time() - t0

        step += 1
        if step % EVAL_EVERY == 0:
            ema_model = (CondUNet() if which == "pixel" else CondMLP()).to(device)
            ema.copy_to(ema_model)
            rf_eval = (CondUNet() if which == "pixel" else CondMLP()).to(device)
            ema_r.copy_to(rf_eval)
            sd = ddim_pixel if which == "pixel" else ddim_latent
            sr = rf_pixel if which == "pixel" else rf_latent
            e_d = evaluate(lambda yb: sd(ema_model, yb), decode_fn)
            e_r = evaluate(lambda yb: sr(rf_eval, yb), decode_fn)
            for name, e, tt_ in (("DDPM", e_d, t_ddpm), ("RF", e_r, t_rf)):
                rows.append(dict(space=which, model=name, seed=seed, step=step,
                                 train_sec=round(tt_, 1), **e))
            log(f"step {step:6d} | DDPM acc={e_d['accuracy']:5.1f}% "
                f"(train {t_ddpm:6.0f}s, gen {e_d['sample_sec']:.2f}+{e_d['decode_sec']:.3f}s) "
                f"| RF acc={e_r['accuracy']:5.1f}% (train {t_rf:6.0f}s, "
                f"gen {e_r['sample_sec']:.2f}+{e_r['decode_sec']:.3f}s)")
            pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
            torch.save(ema_model.state_dict(), f"{SAVE}/bvu_{tag}{sfx}_ddpm_ema.pt")
            torch.save(rf_eval.state_dict(), f"{SAVE}/bvu_{tag}{sfx}_rf.pt")

    log(f"\n저장: {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["pixel", "latent"], required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--center-lambda", type=float, default=0.0,
                    help="latent 전용: v2 방식 center guidance 최종 lambda (0=끔)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.which, a.max_steps or (45000 if a.which == "pixel" else 100000),
        center_lambda=a.center_lambda, seed=a.seed)
