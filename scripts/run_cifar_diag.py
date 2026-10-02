#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CIFAR 픽셀 baseline 진단 — "10% 고정"이 예산 부족인가 버그인가.

문제
----
`cifar_full_pixel_seed0.csv`: 100k step / 13.4M UNet / 9,007초를 써도 정확도가
10k~100k 내내 9.8~11.3% (=무작위)다. 학습이 진행되는데 지표가 전혀 안 움직이는 건
"모델이 약하다"의 모양이 아니라 "샘플러/평가가 깨졌다"의 모양이다.

그래서 예산을 키우기 전에 세 가지를 분리해 잰다.

  A. 모델이 배웠는가      : 실제 이미지에 t 만큼 노이즈를 넣고 1-step x0 복원
                            → 확산모델 자체의 성능. 샘플러와 무관.
  B. 샘플러가 깨졌는가    : DDIM 원본 vs x0 clamp vs DDPM ancestral
                            (T=1000 코사인은 abar[999]=2.4e-9 → sqrt=4.9e-5.
                             x0=(x-...)/4.9e-5 로 오차가 2만배 증폭된다.
                             원본 코드엔 clamp 가 없다.)
  C. 조건부 신호가 약한가 : classifier-free guidance (w=1/1.5/3)
                            조건부 CIFAR 샘플을 분류기로 채점할 땐 CFG 가 사실상 필수다.

픽셀/잠재 양쪽에 같은 하니스를 쓴다 (공정성 규칙 유지).

  python3 run_cifar_diag.py --which pixel  --steps 12000
  python3 run_cifar_diag.py --which latent --steps 12000
"""
import argparse, math, os, time
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import run_cifar_speed as C

dev = C.dev
ABAR = C.ABAR
T_DIFF = C.T_DIFF
OUTDIR = f"{C.ROOT}/report_outputs"
os.makedirs(OUTDIR, exist_ok=True)
def log(m): print(m, flush=True)


# ------------------------------------------------------------- 샘플러들
@torch.no_grad()
def _eps(model, x, tnorm, y, w, ynull=10):
    """CFG. w=1 이면 조건부 그대로(가이던스 없음)."""
    t = torch.full((x.size(0),), tnorm, device=dev)
    if w == 1.0:
        return model(x, t, y)
    xx = torch.cat([x, x]); tt = torch.cat([t, t])
    yy = torch.cat([y, torch.full_like(y, ynull)])
    ec, eu = model(xx, tt, yy).chunk(2)
    return eu + w * (ec - eu)


@torch.no_grad()
def ddim(model, y, shape, steps=100, clamp=False, w=1.0, cv=1.0, tstart=T_DIFF - 1):
    x = torch.randn(y.size(0), *shape, device=dev)
    idx = torch.linspace(tstart, 0, steps, device=dev).long()
    for i in range(len(idx) - 1):
        ti, tj = idx[i].item(), idx[i + 1].item()
        eps = _eps(model, x, ti / (T_DIFF - 1), y, w)
        at, as_ = ABAR[ti], ABAR[tj]
        x0 = (x - torch.sqrt(1 - at) * eps) / torch.sqrt(at)
        if clamp:
            x0 = x0.clamp(-cv, cv)
            eps = (x - torch.sqrt(at) * x0) / torch.sqrt(1 - at)   # eps 재유도(일관성)
        x = torch.sqrt(as_) * x0 + torch.sqrt(1 - as_) * eps
    return x


@torch.no_grad()
def ddpm(model, y, shape, steps=250, clamp=True, w=1.0, cv=1.0, tstart=T_DIFF - 1):
    """strided ancestral. clamp 는 x0 예측에 건다."""
    x = torch.randn(y.size(0), *shape, device=dev)
    idx = torch.linspace(tstart, 0, steps, device=dev).long()
    for i in range(len(idx)):
        ti = idx[i].item()
        tj = idx[i + 1].item() if i + 1 < len(idx) else -1
        at = ABAR[ti]
        as_ = ABAR[tj] if tj >= 0 else torch.tensor(1.0, device=dev)
        eps = _eps(model, x, ti / (T_DIFF - 1), y, w)
        x0 = (x - torch.sqrt(1 - at) * eps) / torch.sqrt(at)
        if clamp: x0 = x0.clamp(-cv, cv)
        # q(x_{s}|x_t,x0) 평균/분산 (DDPM posterior, 스트라이드 일반화)
        beta = 1 - at / as_
        var = beta * (1 - as_) / (1 - at)
        mean = (torch.sqrt(as_) * beta / (1 - at)) * x0 + \
               (torch.sqrt(1 - beta) * (1 - as_) / (1 - at)) * x
        x = mean + (torch.sqrt(var.clamp(min=0)) * torch.randn_like(x) if tj >= 0 else 0)
    return x


# ------------------------------------------------------------- 진단 A
@torch.no_grad()
def denoise_sanity(model, data, y, decode, probe, n=500):
    """실제 데이터에 노이즈를 넣고 1-step x0 복원 → 확산모델 자체 성능."""
    rows = []
    xb = torch.tensor(data[:n]).to(dev); yb = torch.tensor(y[:n])
    for t in (100, 300, 500, 700, 900, 990):
        ab = ABAR[t]
        eps = torch.randn_like(xb)
        xt = torch.sqrt(ab) * xb + torch.sqrt(1 - ab) * eps
        eh = model(xt, torch.full((n,), t / (T_DIFF - 1), device=dev), yb.to(dev))
        x0 = (xt - torch.sqrt(1 - ab) * eh) / torch.sqrt(ab)
        mse = F.mse_loss(x0, xb).item()
        emse = F.mse_loss(eh, eps).item()
        acc = float((probe(decode(x0.clamp(-4, 4).cpu())) == y[:n]).mean() * 100)
        rows.append(dict(t=t, eps_mse=round(emse, 4), x0_mse=round(mse, 4), x0_acc=round(acc, 1)))
    return rows


# ------------------------------------------------------------- 실행
def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    x, y = C.cifar()
    probe = C.Probe(x, y)
    real_acc = float((probe(torch.tensor(x[-2000:])) == y[-2000:]).mean() * 100)
    log(f"[PROBE] 실제 이미지 {real_acc:.1f}%")

    if a.which == "latent":
        ae, ae_sec, (mu, sd) = C.get_ae(x)
        with torch.no_grad():
            Z = torch.cat([ae.encode(torch.tensor(x[i:i+256]).to(dev)).cpu()
                           for i in range(0, len(x), 256)])
            Z = (Z - mu) / sd
            rec = ae.decode((Z[-2000:] * sd + mu).to(dev)).cpu()
        ceil = float((probe(rec) == y[-2000:]).mean() * 100)
        log(f"[AE] 복원 천장 {ceil:.1f}%  잠재 {tuple(Z.shape[1:])}")
        # ★ shape 을 환경변수가 아니라 인코더 실측 출력에서 가져온다.
        #   AE 의 다운샘플 횟수는 round(log2(32/AE_HW)) 라 AE_HW=12 면 nd=1 → 실제 16x16 이다.
        #   기존 코드는 (8,12,12) 노이즈를 샘플링해 24x24 이미지를 디코드하고 있었다.
        data = Z.numpy(); shape = tuple(Z.shape[1:])
        if shape != (C.AE_LAT_CH, C.AE_LAT_HW, C.AE_LAT_HW):
            log(f"[AE] ⚠ 설정 {(C.AE_LAT_CH, C.AE_LAT_HW, C.AE_LAT_HW)} != 실제 {shape} — 실제값을 쓴다")
        def decode(s):
            with torch.no_grad():
                return ae.decode((s * sd + mu).to(dev)).cpu()
    else:
        ceil = real_acc
        data = (x * 2 - 1); shape = (3, 32, 32)
        def decode(s): return ((s.clamp(-1, 1) + 1) / 2)

    model = C.CondUNet(shape[0], shape[1])
    model.y = nn.Embedding(11, 128)          # 10 = null (CFG 용)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=1e-4)
    ema = C.EMA(model, decay=a.ema)
    dl = DataLoader(TensorDataset(torch.tensor(data), torch.tensor(y, dtype=torch.long)),
                    batch_size=C.BATCH, shuffle=True, drop_last=True)
    log(f"[{a.which}] UNet {sum(p.numel() for p in model.parameters())/1e6:.2f}M "
        f"| shape {shape} | drop {a.drop} | ema {a.ema}")

    it = iter(dl); step = 0; run = []
    t0 = time.time()
    while step < a.steps:
        try: xb, yb = next(it)
        except StopIteration: it = iter(dl); xb, yb = next(it)
        xb, yb = xb.to(dev), yb.to(dev)
        if a.drop > 0:
            yb = torch.where(torch.rand_like(yb, dtype=torch.float) < a.drop,
                             torch.full_like(yb, 10), yb)
        ti = torch.randint(0, T_DIFF, (xb.size(0),), device=dev)
        eps = torch.randn_like(xb); ab = ABAR[ti].view(-1, 1, 1, 1)
        xt = torch.sqrt(ab) * xb + torch.sqrt(1 - ab) * eps
        loss = F.mse_loss(model(xt, ti.float() / (T_DIFF - 1), yb), eps)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); ema.update(model)
        run.append(loss.item()); step += 1
        if step % 1000 == 0:
            log(f"  step {step:6d} | loss {np.mean(run[-1000:]):.4f} | {time.time()-t0:.0f}s")

    em = C.CondUNet(shape[0], shape[1]); em.y = nn.Embedding(11, 128)
    em = em.to(dev); ema.copy_to(em); em.eval()

    # ---- 진단 A: 모델이 배웠는가
    log("\n[A] 1-step x0 복원 (샘플러 무관)")
    for r in denoise_sanity(em, data, y, decode, probe):
        log(f"   t={r['t']:4d}  eps_mse {r['eps_mse']:.4f}  x0_mse {r['x0_mse']:.4f}"
            f"  x0 정확도 {r['x0_acc']:5.1f}%")

    # ---- 진단 B/C: 샘플러 × 가이던스
    # x0 clamp 경계. 픽셀 데이터는 [-1,1] 이라 1.0 이 정확한 물리적 상한이지만,
    # 잠재는 채널별 표준화라 std=1 인 가우시안 모양이다. ±1 로 자르면 32% 를
    # 잘라먹으므로 데이터 실측 분위수로 잡는다.
    CV = 1.0 if a.which == "pixel" else round(float(np.quantile(np.abs(data), 0.9999)), 2)
    log(f"\n[B/C] 샘플러 × CFG   (x0 clamp 경계 ±{CV})")
    n = a.eval_n
    yy = torch.arange(10, device=dev).repeat_interleave(n)
    ytrue = yy.cpu().numpy()
    T9 = T_DIFF - 1        # 현재 코드 (abar=2.4e-9, x0 오차 2만배 증폭)
    T3 = 934               # abar=0.0102 → 증폭 9.8배. 나머지는 학습분포와 거의 같다
    cfgs = [("ddim100",                dict(fn="ddim", steps=100, clamp=False, w=1.0, ts=T9)),
            ("ddim100+clamp",          dict(fn="ddim", steps=100, clamp=True,  w=1.0, ts=T9)),
            ("ddim100+clamp+cfg1.5",   dict(fn="ddim", steps=100, clamp=True,  w=1.5, ts=T9)),
            ("ddim100+clamp+cfg3.0",   dict(fn="ddim", steps=100, clamp=True,  w=3.0, ts=T9)),
            ("ddpm250+clamp",          dict(fn="ddpm", steps=250, clamp=True,  w=1.0, ts=T9)),
            ("ddpm250+clamp+cfg3.0",   dict(fn="ddpm", steps=250, clamp=True,  w=3.0, ts=T9)),
            ("ddim100+clamp+cfg3.0@t934", dict(fn="ddim", steps=100, clamp=True, w=3.0, ts=T3)),
            ("ddpm250+clamp+cfg3.0@t934", dict(fn="ddpm", steps=250, clamp=True, w=3.0, ts=T3)),
            ("ddpm250+clamp+cfg5.0@t934", dict(fn="ddpm", steps=250, clamp=True, w=5.0, ts=T3))]
    if a.quick: cfgs = [cfgs[0], cfgs[1], cfgs[3]]
    rows = []
    for name, cf in cfgs:
        fn = ddim if cf["fn"] == "ddim" else ddpm
        g0 = time.time()
        outs = []
        for i in range(0, len(yy), 250):
            outs.append(fn(em, yy[i:i+250], shape, steps=cf["steps"],
                           clamp=cf["clamp"], w=cf["w"], cv=CV, tstart=cf["ts"]).cpu())
        s = torch.cat(outs); img = decode(s)
        sec = time.time() - g0
        acc = float((probe(img) == ytrue).mean() * 100)
        rows.append(dict(which=a.which, steps=a.steps, sampler=name, tstart=cf["ts"], acc=acc,
                         gen_sec_per1000=round(sec / len(yy) * 1000, 2),
                         latent_std=round(float(s.std()), 3), ceiling=ceil))
        log(f"   {name:28s} 정확도 {acc:5.1f}%  생성 {rows[-1]['gen_sec_per1000']:6.2f}s/1000"
            f"  출력std {rows[-1]['latent_std']:.2f}")
        try:
            from torchvision.utils import save_image
            save_image(img[::n][:10], f"{OUTDIR}/diag_{a.which}_{a.steps}_{name}.png", nrow=10)
        except Exception as e:
            log(f"     (그리드 저장 실패: {e})")
    out = f"{C.RESULT}/cifar_diag_{a.which}_{a.steps}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    log(f"\n저장: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["pixel", "latent"], required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--eval-n", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args())
