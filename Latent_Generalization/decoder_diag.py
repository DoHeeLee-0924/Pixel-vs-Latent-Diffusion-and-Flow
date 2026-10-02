#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""디코더 진단 — "확산이 못 배운 건가, 디코더가 약한 건가" 를 가른다.

같은 압축비·같은 차원·같은 천장인 두 잠재(CIFAR 3배의 16x8x8 과 4x16x16)가 생성에서
13%p 갈렸다. 원인을 두 갈래로 나눈다.

  ① 1-step x0 예측 오차 — **모델** 쪽 지표
     실제 잠재를 t 만큼 흐린 뒤 모델에게 깨끗한 잠재를 되돌리게 하고, 그 오차를
     **잠재 단위**로 잰다. 디코더를 통과시키지 않으므로 순수하게 모델 실력이다.
     (잠재는 전부 std=1 로 정규화돼 있어 공간끼리 직접 비교된다)

  ② 디코더 증폭률 — **디코더** 쪽 지표
     잠재를 δ 만큼 흔들었을 때 이미지가 얼마나 흔들리는가. 원소당 RMS 로 재서
     차원 수가 달라도 공정하다.

실측 결론 (2026-09-21): 16x8x8 쪽 모델이 **더 정확한데**(t=500 에서 0.356 vs 0.409)
디코딩하면 더 나쁘다(73.4% vs 87.5%). 즉 모델 탓이 아니라 디코더 탓이다. 잠재 한 칸이
16x8x8 은 4x4=16 픽셀을, 4x16x16 은 2x2=4 픽셀을 책임진다 — 오차가 번지는 범위가 4배다.

    python decoder_diag.py                 # 잠재 run 전부
    python decoder_diag.py --dataset cifar
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.join(os.path.dirname(HERE), "Generate_Model")
sys.path.insert(0, GM)

from gm import classifier as C                                    # noqa: E402
from gm import data as D                                          # noqa: E402
from gm.utils import cuda_setup, load_ckpt                         # noqa: E402
from eval_baseline import rebuild                                  # noqa: E402


@torch.no_grad()
def amplification(sp, x, dev, sigma=0.1, bs=250, seed=0):
    """‖decode(z+δ)−decode(z)‖ / ‖δ‖ — 둘 다 **원소당 RMS** 로 (차원 수 보정)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    num = den = 0.0; nz = npx = 0
    for i in range(0, len(x), bs):
        z = sp.encode(D.to_model(x[i:i + bs]))
        d = sigma * torch.randn(z.shape, device=dev, generator=g)
        a, b = sp.decode(z), sp.decode(z + d)
        num += ((b - a) ** 2).sum().item(); den += (d ** 2).sum().item()
        nz += z.numel(); npx += a.numel()
    return (num / npx) ** 0.5 / (den / nz) ** 0.5


@torch.no_grad()
def x0_error(net, m, sp, x, y, clf, dev, ts, bs=500, seed=0):
    """1-step x0 예측: 잠재 단위 RMSE 와, 그걸 디코딩했을 때의 정확도."""
    out = []
    for t in ts:
        g = torch.Generator(device=dev).manual_seed(seed)
        se = 0.0; n = 0; ok = 0
        for i in range(0, len(x), bs):
            z0 = sp.encode(D.to_model(x[i:i + bs]))
            tt = torch.full((len(z0),), t, device=dev, dtype=torch.long)
            noise = torch.randn(z0.shape, device=dev, generator=g)
            sa, s1m = m.sa[tt][:, None, None, None], m.s1m[tt][:, None, None, None]
            xt = sa * z0 + s1m * noise
            o = net(xt, tt.float() / m.T, y[i:i + bs])
            x0h = m._x0(o.float(), xt.float(), tt)
            se += ((x0h - z0) ** 2).sum().item(); n += z0.numel()
            img = D.to_image(sp.decode(x0h.clamp(-sp.x_clip, sp.x_clip)))
            ok += (C.predict(clf, img) == y[i:i + bs]).sum().item()
        out.append((t, (se / n) ** 0.5, ok / len(x) * 100))
    return out


def main(a):
    dev = torch.device(a.device); cuda_setup()
    rows, cache = [], {}
    cks = sorted(glob.glob(f"{GM}/checkpoints/*_s*.pt"))
    cks = [c for c in cks if "trainlog" not in c and "-lat" in os.path.basename(c)]
    if a.dataset:
        cks = [c for c in cks if os.path.basename(c).startswith(tuple(a.dataset))]
    if a.exclude:
        cks = [c for c in cks if not any(e in os.path.basename(c) for e in a.exclude)]
    print(f"대상 {len(cks)}개\n")
    for p in cks:
        ck = load_ckpt(p, dev); cfg = ck["cfg"]; ds = cfg["dataset"]
        if cfg["method"] != "diffusion":
            continue                       # ①은 확산 정식화 기준이다 (흐름은 x1 추정이라 단위가 다르다)
        net, m, sp = rebuild(cfg, dev)
        net.load_state_dict(ck["ema"]); net.eval()
        if ds not in cache:
            X, Y = D.load(ds, False)
            clf, _ = C.get(ds, dev)
            cache[ds] = (torch.from_numpy(X[:a.n]).to(dev),
                         torch.from_numpy(Y[:a.n]).to(dev), clf)
        x, y, clf = cache[ds]
        amp = amplification(sp, x, dev)
        sc = cfg["space_cfg"]
        cell_px = (32 // sc["z_hw"]) ** 2
        name = f"AE {sc['z_ch']}x{sc['z_hw']}x{sc['z_hw']}" + ("+KL" if cfg.get("kl") else "")
        print(f"[{cfg['name']}]  {name}  셀당 {cell_px}픽셀  증폭률 {amp:.3f}")
        for t, rmse, acc in x0_error(net, m, sp, x, y, clf, dev, a.t):
            rows.append(dict(dataset=ds, run=f"{cfg['name']}_s{ck['step']}", space=name,
                             z_ch=sc["z_ch"], z_hw=sc["z_hw"], cell_px=cell_px,
                             amplification=round(amp, 4), t=t,
                             x0_rmse=round(rmse, 4), decoded_acc=round(acc, 2)))
            print(f"    t={t:4d}  x0 오차 {rmse:.4f}  디코딩 정확도 {acc:5.2f}%")
    out = f"{HERE}/results/decoder_diag.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n저장: results/decoder_diag.csv ({len(rows)}줄)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", nargs="*")
    p.add_argument("--exclude", nargs="*", default=["cg6k", "-sc_", "kl0.001", "_tm_"])
    p.add_argument("--t", type=int, nargs="*", default=[200, 500, 800, 950])
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
