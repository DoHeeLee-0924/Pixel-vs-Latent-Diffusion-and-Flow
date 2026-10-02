#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""σ-천장이 정말 생성 결과를 예측하는가 — 있는 결과만으로 검증한다 (추가 학습 0시간).

배경
----
복원 천장(σ=0)은 **정확한 잠재**를 넣은 값이라, 생성모델이 내놓는 근사 잠재의
운명을 못 본다. 실제로 CIFAR 3배의 두 AE 는 천장이 0.29%p 밖에 안 다른데 생성은
12.93%p 갈렸고, σ=0.3 천장은 그 격차를 13.60%p 로 맞혔다.

그런데 그건 **한 쌍**의 사례다. 그 하나로 "σ-천장을 후보 필터로 쓰자" 고 정하면
n=1 로 도구를 정당화하는 것이다. 그래서 생성 결과가 이미 있는 **모든** 잠재 run 에
대해 σ-천장을 재고, 어느 σ 가 순위를 가장 잘 맞히는지 본다.

방법
----
`results/cnn_<run>.csv` 가 있는 run 마다 체크포인트의 `space_cfg` 로 **생성에 쓰인
바로 그 공간**을 되살린다(이름 매칭 금지 — KL 유무 같은 게 어긋난다). 테스트셋을
encode → σ 노이즈 → decode → CNN 채점.

읽는 법
-------
· 실효 σ   : 그 run 의 생성 정확도와 가장 가까운 σ. 공간마다 다르면 σ-천장은
             "절대값 예측기" 가 아니라 "순위 도구" 다.
· Spearman : 데이터셋 안에서 σ-천장이 생성 정확도 순위를 얼마나 맞히는가.
             σ=0(기존 천장)보다 높아야 σ 열을 쓰는 의미가 있다.

    python sigma_validate.py
"""
import argparse
import glob
import os
import re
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
from gm.latent import (LatentSpace, PCASpace, get_ae, get_pca)     # noqa: E402
from gm.utils import cuda_setup, load_ckpt                         # noqa: E402


def build_space(cfg, dev):
    """체크포인트의 space_cfg 로 공간만 되살린다 (UNet 은 필요 없다)."""
    sc = cfg.get("space_cfg") or {"space": "pixel"}
    if sc["space"] == "latent":
        ae, sec, mu, sd, clip = get_ae(cfg["dataset"], sc["z_ch"], sc["z_hw"],
                                       cfg.get("ae_width", 128),
                                       kl_weight=cfg.get("kl", 0.0), device=dev,
                                       log=lambda *_: None)
        return LatentSpace(cfg["dataset"], ae, mu, sd, clip, sec,
                           scale=sc.get("latent_scale", 1.0))
    if sc["space"] == "pca":
        mean, V, mu, sd, clip, sec = get_pca(cfg["dataset"], sc["z_ch"], sc["z_hw"],
                                             device=dev, log=lambda *_: None)
        return PCASpace(cfg["dataset"], sc["z_ch"], sc["z_hw"], mean, V, mu, sd, clip, sec)
    return None                                   # 픽셀은 잠재 오차 개념이 없다


@torch.no_grad()
def ceil_curve(sp, x, y, clf, sigmas, seed=0, bs=500):
    z = torch.cat([sp.encode(D.to_model(x[i:i + bs])) for i in range(0, len(x), bs)])
    out = {}
    for s in sigmas:
        g = torch.Generator(device=z.device).manual_seed(seed)
        ok = 0
        for i in range(0, len(z), bs):
            zz = z[i:i + bs]
            if s:
                zz = zz + s * torch.randn(zz.shape, device=zz.device, generator=g)
            ok += (C.predict(clf, D.to_image(sp.decode(zz))) == y[i:i + bs]).sum().item()
        out[s] = ok / len(z) * 100
    return out


def main(a):
    dev = torch.device(a.device); cuda_setup()
    sig = a.sigma
    rows, cache = [], {}
    for f in sorted(glob.glob(f"{HERE}/results/cnn_*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        g = d[(d.kind == "gen") & (d.cls.astype(str) == "ALL")]
        if g.empty:
            continue
        r = g.iloc[0]
        if r.space_kind == "pixel":
            continue
        run = r.run
        ck_path = f"{GM}/checkpoints/{run.rsplit('_s', 1)[0]}_s{run.rsplit('_s', 1)[1]}.pt"
        if not os.path.exists(ck_path):
            print(f"[건너뜀] {run} — 체크포인트 없음"); continue
        ck = load_ckpt(ck_path, dev); cfg = ck["cfg"]; ds = cfg["dataset"]
        sp = build_space(cfg, dev)
        if sp is None:
            continue
        if ds not in cache:
            X, Y = D.load(ds, False)
            clf, _ = C.get(ds, dev)
            cache[ds] = (torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev), clf)
        x, y, clf = cache[ds]
        cur = ceil_curve(sp, x, y, clf, sig)
        gen = float(r.acc) * 100
        eff = min(sig, key=lambda s: abs(cur[s] - gen))      # 실효 σ
        rows.append(dict(dataset=ds, run=run, space=r.space, method=r.method,
                         budget="같은 시간" if "_tm_" in run else "같은 step",
                         gen=round(gen, 2), eff_sigma=eff,
                         **{f"s{s:g}": round(cur[s], 2) for s in sig}))
        print(f"  {ds:8s} {r.space:14s} {r.method:9s} 생성 {gen:6.2f}%  "
              f"천장 {cur[0.0]:6.2f}%  실효σ≈{eff:g}", flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(f"{HERE}/results/sigma_validation.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: results/sigma_validation.csv ({len(t)}줄)\n")

    # ── 순위 상관 — σ=0 보다 나은가 ────────────────────────────────────────
    from scipy.stats import spearmanr
    print("데이터셋 안에서 σ-천장이 생성 순위를 맞히는 정도 (Spearman ρ)")
    print(f"{'데이터셋':10s} {'n':>3s} " + " ".join(f"{'σ='+format(s,'g'):>8s}" for s in sig))
    for ds, s_ in t.groupby("dataset"):
        if len(s_) < 3:
            print(f"{ds:10s} {len(s_):3d}  (n<3 — 상관 계산 안 함)"); continue
        cells = []
        for s in sig:
            rho = spearmanr(s_[f"s{s:g}"], s_.gen).statistic
            cells.append(f"{rho:8.3f}")
        print(f"{ds:10s} {len(s_):3d} " + " ".join(cells))
    if len(t) >= 3:
        cells = [f"{spearmanr(t[f's{s:g}'], t.gen).statistic:8.3f}" for s in sig]
        print(f"{'전체':10s} {len(t):3d} " + " ".join(cells))
    print("\n실효 σ 분포:", dict(t.eff_sigma.value_counts().sort_index()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sigma", type=float, nargs="*",
                   default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
