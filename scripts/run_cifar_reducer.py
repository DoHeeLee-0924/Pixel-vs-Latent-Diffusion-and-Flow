#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""④ CIFAR 축소법 비교 — 같은 데이터·같은 하니스에서 잠재공간만 바꾼다.

질문
----
"같은 데이터, 같은 방식이면 **잠재공간만으로** 시간 대비 정확도가 올라가는가?"

MNIST/Fashion 에서는 올라갔다. 단 조건이 있었다 — **복원 가능한 축소법**이어야 한다.
UMAP 은 가역압축이 아니라 디코더가 국소 평균기가 되고 천장에 갇힌다
(MNIST 92.4 / Fashion 66.3 / CIFAR 13.3%). AE 로 갈아끼우자 Fashion 의
−10.2%p 열세가 +3.7%p 우세로 뒤집혔다.

CIFAR 에서 같은 검정을 한다. 단계는 둘이다.

  1단계 (이 스크립트) — **복원 천장**. 확산을 돌리기 전에 상한을 잰다.
      천장 = probe(decode(encode(x))) 정확도. 확산모델이 아무리 잘해도 이걸 못 넘는다.
      여기서 갈리면 확산을 돌릴 필요가 없다. 싸고 결정적이다.

  2단계 (`--diffusion`) — 천장이 살아남은 축소법만 확산까지.

공정성
------
  · 같은 원본 데이터 (CIFAR-10 train 50,000)
  · 같은 채점기 (ViT-SWAG + 로지스틱, 실제 사진 93.0%)
  · 같은 평가 표본 (뒤쪽 2,000장, 로지스틱 학습에 안 쓴 구간)
  · UMAP 은 근사 디코더가 아니라 **`inverse_transform` 직접 호출**로 잰다.
    이게 UMAP 이 낼 수 있는 최선이라 UMAP 에 유리한 조건이다.

  python3 run_cifar_reducer.py                 # 천장 스윕
"""
import argparse, os, time
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

import run_cifar_speed as C
dev = C.dev
CACHE = f"{C.ROOT}/eval_cache/cifar_reducer"; os.makedirs(CACHE, exist_ok=True)
def log(m): print(m, flush=True)

N_EVAL = 2000          # 천장 평가 표본 (x[-2000:])
N_FIT_UMAP = 20000     # UMAP fit 표본. 전체 50k 는 3072차원에서 너무 느리다


# ───────────────────────── flat AE (784 스타일. 공간구조 없이)
class FlatAE(nn.Module):
    def __init__(s, k, w=256):
        super().__init__()
        s.e = nn.Sequential(nn.Flatten(), nn.Linear(3072, 2048), nn.SiLU(),
                            nn.Linear(2048, 1024), nn.SiLU(), nn.Linear(1024, k))
        s.d = nn.Sequential(nn.Linear(k, 1024), nn.SiLU(), nn.Linear(1024, 2048), nn.SiLU(),
                            nn.Linear(2048, 3072))
    def enc(s, x): return s.e(x * 2 - 1)
    def dec(s, z): return torch.sigmoid(s.d(z)).view(-1, 3, 32, 32)


def fit_flat_ae(x, k, epochs=40):
    p = f"{C.SAVE}/cifar_flatae_{k}.pt"
    m = FlatAE(k).to(dev)
    if os.path.exists(p):
        m.load_state_dict(torch.load(p, map_location=dev)); m.eval(); return m, 0.0
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(torch.tensor(x)), batch_size=256, shuffle=True, drop_last=True)
    t0 = time.time()
    for _ in range(epochs):
        for (xb,) in dl:
            xb = xb.to(dev)
            loss = F.mse_loss(m.dec(m.enc(xb)), xb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    sec = time.time() - t0; m.eval(); torch.save(m.state_dict(), p)
    return m, sec


# ───────────────────────── 각 축소법의 (준비시간, 복원이미지)
def recon_pca(x, k):
    t0 = time.time()
    F_ = x.reshape(len(x), -1)
    p = PCA(n_components=k, svd_solver="randomized", random_state=0).fit(F_[:-N_EVAL])
    sec = time.time() - t0
    r = p.inverse_transform(p.transform(F_[-N_EVAL:]))
    return sec, torch.tensor(np.clip(r, 0, 1).reshape(-1, 3, 32, 32).astype(np.float32)), k


def recon_umap(x, k):
    import umap
    t0 = time.time()
    F_ = x.reshape(len(x), -1)[:N_FIT_UMAP]
    um = umap.UMAP(n_components=k, random_state=0, verbose=False).fit(F_)
    fit_sec = time.time() - t0
    ev = x.reshape(len(x), -1)[-N_EVAL:]
    z = um.transform(ev)
    t1 = time.time()
    r = um.inverse_transform(z)          # ★ 근사 디코더가 아니라 진짜 역변환
    inv_sec = time.time() - t1
    log(f"    umap k={k}: fit {fit_sec:.0f}s, inverse_transform {N_EVAL}건 {inv_sec:.0f}s")
    return fit_sec + inv_sec, torch.tensor(np.clip(r, 0, 1).reshape(-1, 3, 32, 32).astype(np.float32)), k


def recon_flat_ae(x, k):
    m, sec = fit_flat_ae(x, k)
    with torch.no_grad():
        r = m.dec(m.enc(torch.tensor(x[-N_EVAL:]).to(dev))).cpu()
    return sec, r, k


def recon_spatial_ae(x, ch, hw):
    C.AE_LAT_CH, C.AE_LAT_HW = ch, hw
    m, sec, (mu, sd) = C.get_ae(x)
    with torch.no_grad():
        z = m.encode(torch.tensor(x[-N_EVAL:]).to(dev))
        r = m.decode(z).cpu()
    return sec, r, int(np.prod(z.shape[1:]))


def main(a):
    x, y = C.cifar()
    probe = C.Probe(x, y)
    real_acc = float((probe(torch.tensor(x[-N_EVAL:])) == y[-N_EVAL:]).mean() * 100)
    log(f"[PROBE] 실제 이미지 {real_acc:.1f}%  ← 모든 천장의 상한\n")

    conds = []
    for k in (2, 8, 32):        conds.append((f"umap k={k}",     lambda k=k: recon_umap(x, k)))
    for k in (32, 256, 1024):   conds.append((f"pca k={k}",      lambda k=k: recon_pca(x, k)))
    for k in (256, 1024):       conds.append((f"ae-flat k={k}",  lambda k=k: recon_flat_ae(x, k)))
    for ch, hw in ((4, 8), (8, 8), (4, 16), (8, 16)):
        conds.append((f"ae-공간 {ch}ch/{hw}", lambda ch=ch, hw=hw: recon_spatial_ae(x, ch, hw)))
    if a.only:
        keep = a.only.split(","); conds = [c for c in conds if any(s in c[0] for s in keep)]

    rows = []
    for name, fn in conds:
        log(f"[{name}]")
        try:
            sec, rec, dim = fn()
        except Exception as e:
            log(f"    실패: {type(e).__name__}: {e}"); continue
        ceil = float((probe(rec) == y[-N_EVAL:]).mean() * 100)
        mse = float(F.mse_loss(rec, torch.tensor(x[-N_EVAL:])))
        rows.append(dict(reducer=name.split()[0], config=name, dim=dim,
                         compression=round(3072 / dim, 2), ceiling=round(ceil, 2),
                         recon_mse=round(mse, 5), prep_sec=round(sec, 1), real_acc=real_acc))
        log(f"    차원 {dim:5d} | 압축 {3072/dim:5.1f}배 | 복원천장 {ceil:5.1f}%"
            f" | MSE {mse:.4f} | 준비 {sec:.0f}s")
        pd.DataFrame(rows).to_csv(f"{C.RESULT}/cifar_reducer_ceiling.csv",
                                  index=False, encoding="utf-8-sig")
    log(f"\n저장: {C.RESULT}/cifar_reducer_ceiling.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="쉼표로 일부만 (예: pca,ae)")
    main(ap.parse_args())
