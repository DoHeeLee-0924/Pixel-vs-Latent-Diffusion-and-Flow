#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""복원 천장 표 — 생성모델 없이 표현공간만 잰다.

    실제 테스트 이미지 → encode → decode → CNN 채점

이 값이 그 표현공간에서 나올 수 있는 정확도의 상한이다. 생성 결과는 이 줄과
나란히 놓아야 읽힌다 (`evalcnn.py` 의 kind=recon 이 같은 것을 run 별로 잰다).

★ 반드시 **테스트셋**으로 잰다
    분류기는 학습셋 전체로 학습됐다. 학습셋으로 천장을 재면 외운 이미지를 복원해
    맞히는 값이 되어 CIFAR 기준 **+6.9%p** 부풀려진다 (2026-09-21 실측).
    학습셋 기준 CIFAR 3배 천장이 99.47% 로 **실제 테스트 정확도 94.07% 보다 높게**
    나왔던 것이 그 증거다.

비교 대상 셋
    · AE          — 합성곱 오토인코더 (Generate_Model 의 체크포인트 재사용)
    · 패치 PCA    — 이미지를 p×p 조각으로 잘라 조각마다 선형 압축 (현재 하니스)
    · 전역 PCA    — 이미지 전체를 한 번에 선형 압축. **패치 때문인지 선형 때문인지**
                    를 가르는 대조군이다

    python ceilings.py                 # 있는 AE 전부 + PCA 두 종
    python ceilings.py --epochs 30 60  # AE 학습 길이 비교 (없으면 그 자리에서 학습)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.join(os.path.dirname(HERE), "Generate_Model")
sys.path.insert(0, GM)

from gm import classifier as C                                    # noqa: E402
from gm import data as D                                          # noqa: E402
from gm.latent import (LatentSpace, PCASpace, _to_patches, ae_path,  # noqa: E402
                       get_ae, get_pca)
from gm.utils import cuda_setup                                    # noqa: E402

from umapspace import get_umap_space                               # noqa: E402

# (dataset, z_ch, z_hw) — 압축비는 데이터셋 채널 수에 따라 달라진다
GRID = {
    "mnist":   [(2, 8)],
    "fashion": [(2, 8)],
    "cifar":   [(4, 8), (8, 8), (16, 8), (4, 16), (8, 16)],
}


@torch.no_grad()
def judge(clf, imgs, y, thr, bs=500):
    ok = unk = 0
    for i in range(0, len(imgs), bs):
        p = F.softmax(clf(D.to_model(imgs[i:i + bs])).float(), 1)
        c, k = p.max(1)
        ok += (k == y[i:i + bs]).sum().item(); unk += (c < thr).sum().item()
    return ok / len(imgs) * 100, unk / len(imgs) * 100


@torch.no_grad()
def encode_all(sp, x, bs=500):
    """★ 한 번만 인코딩한다. UMAP 의 transform 은 CPU 에서 수 분 걸려서, σ 마다 다시
    부르면 측정 시간이 배로 든다 (AE/PCA 는 싸지만 인터페이스를 맞춘다)."""
    return torch.cat([sp.encode(D.to_model(x[i:i + bs])) for i in range(0, len(x), bs)])


@torch.no_grad()
def decode_all(sp, z, sigma=0.0, seed=0, bs=500):
    out = []
    g = torch.Generator(device=z.device).manual_seed(seed)
    for i in range(0, len(z), bs):
        zz = z[i:i + bs]
        if sigma:
            zz = zz + sigma * torch.randn(zz.shape, device=zz.device, generator=g)
        out.append(D.to_image(sp.decode(zz)))
    return torch.cat(out)


@torch.no_grad()
def roundtrip(sp, x, sigma=0.0, seed=0, bs=500):
    """encode → (잠재에 노이즈 σ) → decode.

    σ=0 이 보통 말하는 복원 천장이다. 하지만 **생성모델은 정확한 잠재를 주지 않는다.**
    확산의 1-step x0 오차는 CIFAR 3배 잠재에서 RMSE 0.2~0.6 수준이라(잠재 std=1),
    σ=0.2~0.3 에서 잰 값이 실제로 도달 가능한 상한에 훨씬 가깝다.
    같은 천장(σ=0)을 가진 두 잠재가 σ=0.3 에서 13.7%p 갈린 사례가 있다
    (CIFAR 16x8x8 vs 4x16x16 — 생성 격차 14%p 와 일치)."""
    out = []
    g = torch.Generator(device=x.device).manual_seed(seed)
    for i in range(0, len(x), bs):
        z = sp.encode(D.to_model(x[i:i + bs]))
        if sigma:
            z = z + sigma * torch.randn(z.shape, device=z.device, generator=g)
        out.append(D.to_image(sp.decode(z)))
    return torch.cat(out)


def measure(sp, x, y, clf, thr, sigmas):
    """한 공간을 한 번 인코딩해 σ=0 과 σ>0 를 모두 잰다.
    → (정확도, unknown, psnr, {ceil_s…})"""
    z = encode_all(sp, x)
    r0 = decode_all(sp, z)
    ac, un = judge(clf, r0, y, thr)
    rb = {f"ceil_s{s:g}": round(judge(clf, decode_all(sp, z, s), y, thr)[0], 2)
          for s in sigmas}
    return ac, un, psnr(x, r0), rb


def psnr(a, b):
    return 10 * np.log10(255.0 ** 2 / ((a.float() - b.float()) ** 2).mean().item())


def global_pca(ds, dim, dev, n_fit=20000):
    """전역 PCA — 공분산 고유분해로 맞춘다 (GPU SVD 는 이 장비에서 cusolver 오류)."""
    X, _ = D.load(ds, True)
    Xf = D.to_model(torch.from_numpy(X[:n_fit])).reshape(n_fit, -1)
    m = Xf.mean(0); Xc = Xf - m
    cov = (Xc.T @ Xc) / len(Xc)
    w, Q = torch.linalg.eigh(cov.double())            # CPU
    V = Q[:, -dim:].flip(1).float().to(dev)
    ev = float(w.flip(0)[:dim].sum() / w.clamp(min=0).sum())
    return m.to(dev), V, ev


class _GlobalPCASpace:
    """전역 PCA 를 다른 공간들과 같은 인터페이스로 감싼다.

    ★ z 를 **성분별 std=1 로 정규화**한다. 그래야 σ(잠재 노이즈)가 AE·패치PCA 와
      같은 단위가 된다. 정규화 없이 재면 분산이 큰 앞쪽 성분에만 노이즈가 묻혀
      내성이 과대평가된다."""

    NAME = "pca_global"

    def __init__(self, mean, V, zmu, zsd, shape):
        self.mean, self.V, self.zmu, self.zsd, self._shape = mean, V, zmu, zsd, shape

    def encode(self, x):
        return ((x.reshape(len(x), -1) - self.mean) @ self.V - self.zmu) / self.zsd

    def decode(self, z):
        v = (z * self.zsd + self.zmu) @ self.V.T + self.mean
        return v.reshape(-1, *self._shape).clamp(-1, 1)


# ★ main 에 @torch.no_grad() 를 붙이면 --train 의 AE 학습이 죽는다 (2026-09-21 실수).
#   측정 함수(judge/roundtrip)에만 붙이고, 여기서는 필요한 곳만 with 로 감싼다.
def main(a):
    dev = torch.device(a.device); cuda_setup()
    rows = []
    for ds in a.dataset:
        X, Y = D.load(ds, False)                       # ★ 테스트셋
        x = torch.from_numpy(X).to(dev); y = torch.from_numpy(Y).to(dev)
        clf, _ = C.get(ds, dev)
        with torch.no_grad():
            p = F.softmax(clf(D.to_model(x)).float(), 1)
        thr = float(np.quantile(p.max(1).values.cpu().numpy(), a.q))
        ch = D.SPEC[ds]["ch"]
        acc, unk = judge(clf, x, y, thr)
        print(f"\n=== {ds}  (테스트 {len(x):,}장 · unknown 임계 {thr:.4f})")
        print(f"  {'실제 이미지':30s} {acc:6.2f}%  unknown {unk:5.1f}%")
        rows.append(dict(dataset=ds, space="실제 이미지", kind="real", z_ch=0, z_hw=0,
                         dim=ch * 1024, compression=1.0, width=0, epochs=0, kl=0.0,
                         ceiling=round(acc, 2), unknown=round(unk, 2), psnr=np.nan,
                         explained_var=np.nan, prep_sec=0.0))
        grid = ([tuple(int(v) for v in g.split(":")) for g in a.grid] if a.grid
                else GRID[ds])
        for zc, zh in grid:
            dim = zc * zh * zh; comp = round(ch * 1024 / dim, 2); pp = 32 // zh
            for w in a.width:
                for ep in a.epochs:
                    if not os.path.exists(ae_path(ds, zc, zh, w, a.kl, ep)) and not a.train:
                        print(f"  (건너뜀: AE {zc}x{zh} w{w} e{ep} 체크포인트 없음 — --train 이면 학습)")
                        continue
                    ae, sec, mu, sd, clip = get_ae(ds, zc, zh, w, epochs=ep,
                                                   kl_weight=a.kl, device=dev, log=lambda *_: None)
                    sp = LatentSpace(ds, ae, mu, sd, clip, sec)
                    ac, un, ps, rb = measure(sp, x, y, clf, thr, a.sigma)
                    rows.append(dict(**rb, dataset=ds, space=f"AE {zc}x{zh}x{zh}", kind="ae",
                                     z_ch=zc, z_hw=zh, dim=dim, compression=comp, width=w,
                                     epochs=ep, kl=a.kl, ceiling=round(ac, 2),
                                     unknown=round(un, 2), psnr=round(ps, 2),
                                     explained_var=np.nan, prep_sec=round(sec, 1)))
                    print(f"  {f'AE {zc}x{zh}x{zh} w{w} e{ep} ({comp}배)':30s} {ac:6.2f}%  "
                          f"unknown {un:5.1f}%  PSNR {rows[-1]['psnr']:5.2f}dB  "
                          + "  ".join(f"σ{k[6:]} {v:.1f}%" for k, v in rb.items()))
            if not a.pca:
                continue
            # 패치 PCA — 현재 하니스가 쓰는 방식
            mean, V, pmu, psd, pclip, psec = get_pca(ds, zc, zh, device=dev, log=lambda *_: None)
            sp = PCASpace(ds, zc, zh, mean, V, pmu, psd, pclip, psec)
            ac, un, ps, rb = measure(sp, x, y, clf, thr, a.sigma)
            Xtr, _ = D.load(ds, True)
            v, _ = _to_patches(D.to_model(torch.from_numpy(Xtr[:20000]).to(dev)), pp)
            vc = v - mean; ev = float(((vc @ V) ** 2).sum() / (vc ** 2).sum())
            rows.append(dict(**rb, dataset=ds, space=f"패치PCA {zc}x{zh}x{zh}", kind="pca_patch",
                             z_ch=zc, z_hw=zh, dim=dim, compression=comp, width=0, epochs=0,
                             kl=0.0, ceiling=round(ac, 2), unknown=round(un, 2),
                             psnr=round(ps, 2), explained_var=round(ev * 100, 2),
                             prep_sec=round(psec, 1)))
            print(f"  {f'패치PCA {pp}x{pp}조각 ({comp}배)':30s} {ac:6.2f}%  unknown {un:5.1f}%  "
                  f"PSNR {rows[-1]['psnr']:5.2f}dB  설명분산 {ev*100:5.1f}%  "
                  + "  ".join(f"σ{kk[6:]} {v:.1f}%" for kk, v in rb.items()))
            # 전역 PCA — 같은 차원. '패치 탓인가 선형 탓인가' 를 가른다
            m, Vg, ev = global_pca(ds, dim, dev)
            with torch.no_grad():
                zt = (D.to_model(x[:5000]).reshape(5000, -1) - m) @ Vg
            gsp = _GlobalPCASpace(m, Vg, zt.mean(0, keepdim=True),
                                  zt.std(0, keepdim=True).clamp_min(1e-6), tuple(x.shape[1:]))
            ac, un, ps, rb = measure(gsp, x, y, clf, thr, a.sigma)
            rows.append(dict(**rb, dataset=ds, space=f"전역PCA k={dim}", kind="pca_global",
                             z_ch=0, z_hw=0, dim=dim, compression=comp, width=0, epochs=0,
                             kl=0.0, ceiling=round(ac, 2), unknown=round(un, 2),
                             psnr=round(ps, 2), explained_var=round(ev * 100, 2),
                             prep_sec=np.nan))
            print(f"  {f'전역PCA k={dim} ({comp}배)':30s} {ac:6.2f}%  unknown {un:5.1f}%  "
                  f"PSNR {rows[-1]['psnr']:5.2f}dB  설명분산 {ev*100:5.1f}%  "
                  + "  ".join(f"σ{kk[6:]} {v:.1f}%" for kk, v in rb.items()))

        # ── UMAP — 역변환이 없어 디코더를 따로 학습한다 (umapspace.py 참고) ──
        for k in a.umap:
            sp = get_umap_space(ds, k=k, device=a.device, log=print)
            ac, un, ps, rb = measure(sp, x, y, clf, thr, a.sigma)
            rows.append(dict(**rb, dataset=ds, space=f"UMAP k={k}", kind="umap",
                             z_ch=0, z_hw=0, dim=k, compression=round(ch * 1024 / k, 2),
                             width=0, epochs=0, kl=0.0, ceiling=round(ac, 2),
                             unknown=round(un, 2), psnr=round(ps, 2),
                             explained_var=np.nan, prep_sec=round(sp.prep_seconds, 1)))
            print(f"  {f'UMAP k={k} ({sp.compression()}배)':30s} {ac:6.2f}%  unknown {un:5.1f}%  "
                  f"PSNR {rows[-1]['psnr']:5.2f}dB  준비 {sp.prep_seconds:.0f}s  "
                  + "  ".join(f"σ{kk[6:]} {v:.1f}%" for kk, v in rb.items()))

    out = f"{HERE}/results/{a.out}"
    df = pd.DataFrame(rows)
    if os.path.exists(out) and not a.overwrite:
        df = pd.concat([pd.read_csv(out, encoding="utf-8-sig"), df], ignore_index=True)
        df = df.drop_duplicates(subset=["dataset", "space", "width", "epochs", "kl"], keep="last")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n저장: results/{a.out}  ({len(df)}줄)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", nargs="*", default=["mnist", "fashion", "cifar"])
    p.add_argument("--grid", nargs="*", help="z_ch:z_hw 목록. 생략하면 데이터셋 기본 격자")
    p.add_argument("--umap", type=int, nargs="*", default=[],
                   help="UMAP 차원 목록 (예: --umap 2 8 32). 기본은 끔 — fit 이 느리다")
    p.add_argument("--width", type=int, nargs="*", default=[128])
    p.add_argument("--epochs", type=int, nargs="*", default=[30])
    p.add_argument("--kl", type=float, default=1e-6)
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--sigma", type=float, nargs="*", default=[0.1, 0.2, 0.3],
                   help="노이즈 내성 천장을 잴 잠재 노이즈 크기 (잠재 std=1 기준)")
    p.add_argument("--pca", action="store_true", default=True)
    p.add_argument("--no-pca", dest="pca", action="store_false")
    p.add_argument("--train", action="store_true", help="AE 체크포인트가 없으면 학습한다")
    p.add_argument("--out", default="ceilings_test.csv")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
