#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""배속을 혼잡에 강하게 재는 스크립트.

왜 필요한가
-----------
이 서버는 공유 장비다 (2026-08-27 확인: 타 사용자가 두 GPU 에서 주피터 커널 7개를
11~12시간 점유 중). 그래서 벽시계 절대시간은 재현되지 않는다. 실제로 완전히 동일한
작업인 MNIST 픽셀 학습(6710s)과 Fashion 픽셀 학습(4862s)이 같은 순차 실행 안에서
1.38배 차이 났다.

순차 측정(픽셀 전부 → 잠재 전부)은 두 방법이 서로 다른 시간대의 혼잡을 겪으므로
비율까지 오염된다. 교대 측정은 같은 혼잡 구간을 번갈아 겪으므로 라운드 안에서의
비율이 살아남는다. 라운드별 비율의 중앙값과 산포를 함께 보고한다.

  python3 run_timing_interleaved.py --dataset mnist
"""
import argparse, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
import run_baseline_vs_umap as B
import run_reducer_sweep as RS

dev = B.device
RESULT = B.RESULT
ROUNDS = int(os.environ.get("ROUNDS", 8))
STEPS_PER_ROUND = int(os.environ.get("SPR", 150))
N_GEN = int(os.environ.get("N_GEN", 200))
# 잠재는 픽셀보다 30~500배 싸서 한 블록이 수십 ms 밖에 안 된다. 그 해상도로는
# GC·스케줄링 한 번이 수십 %로 잡힌다 (실측: 잠재 생성 이탈 43% vs 픽셀 1.6%).
# 그래서 잠재만 여러 번 반복해 총시간으로 나눈다 — 블록을 1초 이상으로 키운다.
LAT_REP_TR = int(os.environ.get("LAT_REP_TR", 10))
LAT_REP_GEN = int(os.environ.get("LAT_REP_GEN", 20))


def log(m): print(m, flush=True)


def main(a):
    from torchvision import datasets, transforms
    X, y, _ = RS.load(a.dataset)
    Zw, dec, _ = RS.get_latent(a.dataset, "ae", 32, X, y)

    ds = (datasets.MNIST if a.dataset == "mnist" else datasets.FashionMNIST)(
        f"{B.ROOT}/data", train=True, download=True, transform=transforms.ToTensor())
    dl = DataLoader(ds, batch_size=B.BATCH, shuffle=True, num_workers=2,
                    pin_memory=True, drop_last=True, persistent_workers=True)
    it = iter(dl)

    torch.manual_seed(0)
    pm = B.CondUNet().to(dev)
    popt = torch.optim.AdamW(pm.parameters(), lr=B.LR, weight_decay=1e-4)
    lm_ = RS.MLP(32).to(dev)
    lopt = torch.optim.AdamW(lm_.parameters(), lr=2e-4, weight_decay=1e-4)
    Zt = torch.tensor(Zw); Yt = torch.tensor(y, dtype=torch.long)

    n_p = sum(p.numel() for p in pm.parameters())
    n_l = sum(p.numel() for p in lm_.parameters())
    log(f"[파라미터] 픽셀 UNet {n_p/1e6:.2f}M  vs  잠재 MLP {n_l/1e6:.2f}M  ({n_p/n_l:.1f}배)")

    def pixel_steps(n):
        nonlocal it
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(n):
            try: xb, yb = next(it)
            except StopIteration: it = iter(dl); xb, yb = next(it)
            xb = (xb.to(dev, non_blocking=True) * 2 - 1); yb = yb.to(dev, non_blocking=True)
            ti = torch.randint(0, B.T, (xb.size(0),), device=dev); eps = torch.randn_like(xb)
            ab = B.abar[ti].view(-1, 1, 1, 1)
            xt = torch.sqrt(ab) * xb + torch.sqrt(1 - ab) * eps
            l = F.mse_loss(pm(xt, ti.float() / (B.T - 1), yb), eps)
            popt.zero_grad(set_to_none=True); l.backward()
            torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0); popt.step()
        torch.cuda.synchronize(); return time.time() - t0

    def latent_steps(n, rep=1):
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(n * rep):
            i = torch.randint(0, len(Zt), (256,)); x = Zt[i].to(dev); yy = Yt[i].to(dev)
            x0 = torch.randn_like(x); tt = torch.rand(256, device=dev); tv = tt.view(-1, 1)
            xr = (1 - tv) * x0 + tv * x
            l = F.mse_loss(lm_(xr, tt, yy), x - x0)
            lopt.zero_grad(set_to_none=True); l.backward()
            torch.nn.utils.clip_grad_norm_(lm_.parameters(), 1.0); lopt.step()
        torch.cuda.synchronize(); return (time.time() - t0) / rep

    @torch.no_grad()
    def pixel_gen(n):
        yy = torch.full((n,), 0, device=dev, dtype=torch.long)
        torch.cuda.synchronize(); t0 = time.time()
        B.ddim_pixel(pm, yy)
        torch.cuda.synchronize(); return time.time() - t0

    @torch.no_grad()
    def latent_gen(n, rep=1):
        yy = torch.full((n,), 0, device=dev, dtype=torch.long)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(rep):
            dec(RS.sample(lm_, yy, 32))      # 디코딩까지 포함해야 공정하다
        torch.cuda.synchronize(); return (time.time() - t0) / rep

    # 워밍업을 넉넉히 — R0 이 튀는 원인이 클럭 부스트였다
    log("[워밍업]")
    for _ in range(3): pixel_steps(20); latent_steps(50); pixel_gen(64); latent_gen(64)
    log(f"  잠재 블록 반복: 학습 x{LAT_REP_TR}, 생성 x{LAT_REP_GEN} (측정 해상도 확보)")

    rows = []
    for r in range(ROUNDS):
        # 학습: 픽셀 → 잠재 → 잠재 → 픽셀 (순서 편향 제거)
        tp1 = pixel_steps(STEPS_PER_ROUND); tl1 = latent_steps(STEPS_PER_ROUND, LAT_REP_TR)
        tl2 = latent_steps(STEPS_PER_ROUND, LAT_REP_TR); tp2 = pixel_steps(STEPS_PER_ROUND)
        tp, tl = (tp1 + tp2) / 2, (tl1 + tl2) / 2
        gp1 = pixel_gen(N_GEN); gl1 = latent_gen(N_GEN, LAT_REP_GEN)
        gl2 = latent_gen(N_GEN, LAT_REP_GEN); gp2 = pixel_gen(N_GEN)
        gp, gl = (gp1 + gp2) / 2, (gl1 + gl2) / 2
        rows.append(dict(round=r, 픽셀_s_per_step=tp / STEPS_PER_ROUND,
                         잠재_s_per_step=tl / STEPS_PER_ROUND, 학습_배=tp / tl,
                         픽셀_s_per1000=gp / N_GEN * 1000,
                         잠재_s_per1000=gl / N_GEN * 1000, 생성_배=gp / gl))
        log(f"  R{r}  학습 {tp/STEPS_PER_ROUND*1000:6.1f} vs {tl/STEPS_PER_ROUND*1000:5.2f} ms/step "
            f"→ {tp/tl:5.1f}배 | 생성 {gp/N_GEN*1000:6.2f} vs {gl/N_GEN*1000:5.3f} s/1000 → {gp/gl:6.1f}배")

    d = pd.DataFrame(rows)
    out = f"{RESULT}/timing_interleaved_{a.dataset}.csv"
    d.to_csv(out, index=False, encoding="utf-8-sig")
    log("\n" + "=" * 76)
    log(f"[{a.dataset}] 교대 측정 {ROUNDS}라운드 — 라운드별 비율의 분포")
    log("=" * 76)
    for col in ("학습_배", "생성_배"):
        v = d[col].values
        log(f"  {col:8s} 중앙값 {np.median(v):6.1f}  [최소 {v.min():.1f}, 최대 {v.max():.1f}]  "
            f"변동계수 {v.std()/v.mean()*100:.1f}%")
    for c, lab in (("픽셀_s_per_step","픽셀 학습"),("잠재_s_per_step","잠재 학습"),
                   ("픽셀_s_per1000","픽셀 생성"),("잠재_s_per1000","잠재 생성")):
        v = d[c].values
        log(f"  {lab} 중앙값 대비 최대이탈 {abs(v/np.median(v)-1).max()*100:5.1f}%")
    log(f"\n  절대시간 변동(혼잡의 크기): 픽셀 학습 ms/step "
        f"{d.픽셀_s_per_step.min()*1000:.1f}~{d.픽셀_s_per_step.max()*1000:.1f} "
        f"({d.픽셀_s_per_step.max()/d.픽셀_s_per_step.min():.2f}배)")
    log(f"\n저장: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="mnist",
                                                    choices=["mnist", "fashion"])
    main(ap.parse_args())
