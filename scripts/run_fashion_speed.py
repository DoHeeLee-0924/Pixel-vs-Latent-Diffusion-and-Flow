#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fashion-MNIST 시간 대비 정확도 — 픽셀 vs UMAP 잠재.

MNIST 에서 얻은 주 주장의 두 번째 증거점.
    MNIST: 정확도 동등(p=0.556), 학습 8.1배, 생성 23.3배 (seed 3)

검증 전 예측 (박아둔다)
    1) 속도비는 데이터셋과 무관하게 유지된다 — 둘 다 28x28 흑백, 동일 아키텍처
       학습 7~9배, 생성 20~26배
    2) 정확도는 잠재가 진다 — Fashion 디코더 천장이 65.8% (실측),
       픽셀 상한은 분류기 한계 91.0%
       픽셀 80~88%, 잠재 55~65%

측정 규약은 MNIST(run_baseline_vs_umap.py)와 동일하게 맞춘다. 다른 건 데이터뿐이다.
단 MNIST 는 11-class + unknown(conf<0.80) 규약이었고 Fashion 분류기는 10-class 라,
argmax 정확도와 0.80 임계 적용 정확도를 **둘 다** 기록한다.
(Fashion 내부 비교는 어느 쪽이든 공정, MNIST 와의 교차비교는 accuracy_thr 사용)

  python3 run_fashion_speed.py --which pixel  --seed 0
  python3 run_fashion_speed.py --which latent --seed 0 --center-lambda 6
"""
import argparse, math, os, time
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

import run_baseline_vs_umap as B          # ResBlk/CondUNet/CondMLP/EMA/abar/T 재사용
import run_fashion_pipeline as FP         # Dec / SmallCNN

ROOT, SAVE, RESULT = B.ROOT, B.SAVE, B.RESULT
dev = B.device
UNK_THR = B.UNKNOWN_THRESHOLD             # 0.80, MNIST 와 동일
BATCH, LR, EVAL_EVERY = B.BATCH, B.LR, B.EVAL_EVERY
N_EVAL = B.N_EVAL_PER_CLASS
def log(m): print(m, flush=True)

clf_f = FP.SmallCNN().to(dev)
clf_f.load_state_dict(torch.load(f"{SAVE}/clf_fashion.pt", map_location=dev))
clf_f.eval(); [p.requires_grad_(False) for p in clf_f.parameters()]

@torch.no_grad()
def judge(x01, y):
    """argmax 정확도와 conf>=0.80 정확도를 함께 낸다."""
    p = torch.softmax(clf_f(x01.view(-1,1,28,28)), 1)
    conf, pred = p.max(1)
    ok = (pred == y)
    return int(ok.sum()), int((ok & (conf >= UNK_THR)).sum())

def evaluate(sample_fn, decode_fn=None, n_per_class=N_EVAL, batch=100):
    c = c_thr = 0; t_s = t_d = 0.0
    for d in range(10):
        rem = n_per_class
        while rem > 0:
            b = min(batch, rem)
            y = torch.full((b,), d, device=dev, dtype=torch.long)
            torch.cuda.synchronize(); t0=time.time()
            out = sample_fn(y)
            torch.cuda.synchronize(); t_s += time.time()-t0
            if decode_fn is not None:
                torch.cuda.synchronize(); t0=time.time()
                x01 = decode_fn(out)
                torch.cuda.synchronize(); t_d += time.time()-t0
            else:
                x01 = (out.clamp(-1,1)+1)/2
            a,b2 = judge(x01, y); c += a; c_thr += b2
            rem -= b
    n = n_per_class*10
    return dict(accuracy=c/n*100, accuracy_thr=c_thr/n*100,
                sample_sec=round(t_s,3), decode_sec=round(t_d,3), n=n)

def run(which, max_steps, center_lambda, seed):
    import random as _r
    _r.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tag = which if center_lambda<=0 else f"{which}_cg{center_lambda:g}"
    out_csv = f"{RESULT}/fashion_speed_{tag}_seed{seed}.csv"
    centers_t = radii_t = None

    if which == "pixel":
        ds = datasets.FashionMNIST(f"{ROOT}/data", train=True, download=True,
                                   transform=transforms.ToTensor())
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                        pin_memory=True, drop_last=True)
        ddpm, rf = B.CondUNet().to(dev), B.CondUNet().to(dev)
        decode_fn = None
        log(f"[pixel] CondUNet {sum(p.numel() for p in ddpm.parameters())/1e6:.2f}M")
    else:
        Z = np.load(f"{SAVE}/Z_train_fashion.npy")
        mu, sd = np.load(f"{SAVE}/z_mu_fashion.npy"), np.load(f"{SAVE}/z_std_fashion.npy")
        Zw = ((Z-mu)/sd).astype(np.float32)
        yt = np.load(f"{SAVE}/y_train_fashion.npy")
        dl = DataLoader(TensorDataset(torch.tensor(Zw), torch.tensor(yt, dtype=torch.long)),
                        batch_size=BATCH, shuffle=True, num_workers=0,
                        pin_memory=True, drop_last=True)
        ddpm, rf = B.CondMLP().to(dev), B.CondMLP().to(dev)
        dec = FP.Dec().to(dev)
        dec.load_state_dict(torch.load(f"{SAVE}/FashionDecoder_wkl0p05.pt", map_location=dev))
        dec.eval()
        @torch.no_grad()
        def decode_fn(z): return dec(z)
        if center_lambda > 0:
            cs, rs = [], []
            for d_ in range(10):
                p_ = Zw[yt==d_]; c_ = p_.mean(0); cs.append(c_)
                rs.append(float(np.quantile(np.linalg.norm(p_-c_,axis=1), 0.90)))
            centers_t = torch.tensor(np.stack(cs), dtype=torch.float32, device=dev)
            radii_t = torch.tensor(np.array(rs), dtype=torch.float32, device=dev)
            log(f"[latent] center guidance λ={center_lambda:g}")
        log(f"[latent] CondMLP {sum(p.numel() for p in ddpm.parameters())/1e6:.2f}M "
            f"+ 디코더 {sum(p.numel() for p in dec.parameters())/1e6:.2f}M")

    opt_d = torch.optim.AdamW(ddpm.parameters(), lr=LR, weight_decay=1e-4)
    opt_r = torch.optim.AdamW(rf.parameters(), lr=LR, weight_decay=1e-4)
    ema = B.EMA(ddpm, decay=0.999)
    ema_r = B.EMA(rf, decay=0.999)   # RF 에도 EMA (MNIST 쪽과 동일 규약)
    rows=[]; it=iter(dl); step=0; t_ddpm=t_rf=0.0
    while step < max_steps:
        try: x,y = next(it)
        except StopIteration: it=iter(dl); x,y = next(it)
        x,y = x.to(dev,non_blocking=True), y.to(dev,non_blocking=True)
        if which=="pixel": x = x*2-1
        bs = x.size(0)

        torch.cuda.synchronize(); t0=time.time()
        ti = torch.randint(0,B.T,(bs,),device=dev); eps=torch.randn_like(x)
        a = B.abar[ti].view(-1,*([1]*(x.dim()-1)))
        xt = torch.sqrt(a)*x + torch.sqrt(1-a)*eps
        eh = ddpm(xt, ti.float()/(B.T-1), y)
        ld = F.mse_loss(eh, eps)
        if centers_t is not None:
            z0 = (xt - torch.sqrt(1-a)*eh)/torch.sqrt(a)
            lam = B.center_lambda_schedule(step+1, max_steps, center_lambda)
            if lam>0: ld = ld + lam*B.center_guidance_loss(z0,y,centers_t,radii_t)
        opt_d.zero_grad(set_to_none=True); ld.backward()
        torch.nn.utils.clip_grad_norm_(ddpm.parameters(), 1.0)
        opt_d.step(); ema.update(ddpm)
        torch.cuda.synchronize(); t_ddpm += time.time()-t0

        torch.cuda.synchronize(); t0=time.time()
        x0 = torch.randn_like(x); tt = torch.rand(bs,device=dev)
        tv = tt.view(-1,*([1]*(x.dim()-1)))
        xr = (1-tv)*x0 + tv*x
        vh = rf(xr, tt, y); lr_ = F.mse_loss(vh, x-x0)
        if centers_t is not None:
            x1 = xr + (1-tv)*vh
            lam = B.center_lambda_schedule(step+1, max_steps, center_lambda)
            if lam>0: lr_ = lr_ + lam*B.center_guidance_loss(x1,y,centers_t,radii_t)
        opt_r.zero_grad(set_to_none=True); lr_.backward()
        torch.nn.utils.clip_grad_norm_(rf.parameters(), 1.0)
        opt_r.step(); ema_r.update(rf)
        torch.cuda.synchronize(); t_rf += time.time()-t0
        step += 1

        if step % EVAL_EVERY == 0 or step == max_steps:
            em = (B.CondUNet() if which=="pixel" else B.CondMLP()).to(dev); ema.copy_to(em)
            rfe = (B.CondUNet() if which=="pixel" else B.CondMLP()).to(dev); ema_r.copy_to(rfe)
            sd_ = B.ddim_pixel if which=="pixel" else B.ddim_latent
            sr_ = B.rf_pixel   if which=="pixel" else B.rf_latent
            ed = evaluate(lambda yb: sd_(em, yb), decode_fn)
            er = evaluate(lambda yb: sr_(rfe, yb), decode_fn)
            for nm,e,tt_ in (("DDPM",ed,t_ddpm),("RF",er,t_rf)):
                rows.append(dict(space=which, model=nm, seed=seed, step=step,
                                 train_sec=round(tt_,1), **e))
            log(f"step {step:6d} | DDPM {ed['accuracy']:5.1f}%/{ed['accuracy_thr']:5.1f}% "
                f"({t_ddpm:5.0f}s) | RF {er['accuracy']:5.1f}%/{er['accuracy_thr']:5.1f}% ({t_rf:5.0f}s)")
            pd.DataFrame(rows).to_csv(out_csv,index=False,encoding="utf-8-sig")
            del em, rfe; torch.cuda.empty_cache()
    log(f"저장: {out_csv}")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--which",choices=["pixel","latent"],required=True)
    ap.add_argument("--center-lambda",type=float,default=0.0)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--max-steps",type=int,default=None)
    a=ap.parse_args()
    run(a.which, a.max_steps or (45000 if a.which=="pixel" else 100000),
        a.center_lambda, a.seed)
