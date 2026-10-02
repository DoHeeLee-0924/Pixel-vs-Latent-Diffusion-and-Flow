#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""확률적 샘플러를 두 방법에 **같은 세기로** 맞췄을 때 결과가 붙는가.

왜 필요한가
-----------
확산에는 확률성 손잡이 `eta` 가 있고(0=DDIM, 1=DDPM), 흐름에는 원래 없어서 새로 만들었다
(`gm/flow.py` 의 `euler_sde`, 손잡이는 `churn`). 그런데 **한쪽만 켜면** "방법의 차이" 가
아니라 "샘플러를 한쪽만 바꾼 차이" 가 결과에 섞인다 (RQ2 의 답이 조작된다).

그래서 두 손잡이를 같은 세기로 맞춘다. 두 과정은 경로가 달라(확산=분산보존, 흐름=직선)
완전 등가가 없으므로, **비교 가능한 무차원량**을 맞춘다 —
**그 시점 노이즈 성분 분산 대비 매 스텝 주입량**.

    확산 eta=1 :  평균 0.1282 · 중앙값 0.0802   (마지막 스텝 하나가 1.000 이라 평균이 들린다)
    맞추는 churn:  평균 기준 0.613 · 중앙값 기준 0.760

★ 이건 튜닝이 아니라 **규약**이다. "잘 나오는 churn" 을 고르는 게 아니라 "확산과 같은
  노이즈 예산" 을 계산으로 정한다. 이 프로젝트의 원칙(손잡이를 돌려 되는 조건을 찾지
  않는다)을 지키려면 이 순서여야 한다.

    python match_check.py --n 2000
"""
import argparse
import os
import sys

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.join(os.path.dirname(HERE), "Generate_Model")
sys.path.insert(0, GM)

from gm import classifier as C                                    # noqa: E402
from gm import data as D                                          # noqa: E402
from gm import sampling as S                                      # noqa: E402
from gm.utils import cuda_setup, load_ckpt                         # noqa: E402
from eval_baseline import rebuild                                  # noqa: E402

# (데이터셋, 공간이름, diffusion 체크포인트, flow 체크포인트)
PAIRS = [
    ("cifar", "AE 4x16x16", "cifar_diffusion-lat4x16kl_seed0_s100000",
     "cifar_flow-lat4x16kl_seed0_s100000"),
    ("cifar", "AE 16x8x8", "cifar_diffusion-lat16x8kl_seed0_s100000",
     "cifar_flow-lat16x8kl_seed0_s100000"),
    ("cifar", "pixel", "cifar_diffusion_seed0_s100000", "cifar_flow_seed0_s100000"),
    ("mnist", "AE 2x8x8+KL", "mnist_diffusion-lat2x8kl_seed0_s30000",
     "mnist_flow-lat2x8kl_seed0_s30000"),
    ("fashion", "AE 2x8x8+KL", "fashion_diffusion-lat2x8kl_seed0_s30000",
     "fashion_flow-lat2x8kl_seed0_s30000"),
]


@torch.no_grad()
def run(tag, ds, sampler, a, dev, clf, **extra):
    ck = load_ckpt(f"{GM}/checkpoints/{tag}.pt", dev)
    net, m, sp = rebuild(ck["cfg"], dev)
    net.load_state_dict(ck["ema"]); net.eval()
    per = S.ORDER[sampler]
    x, y, st = S.generate(net, m, a.n, ds, w=1.0, steps=max(1, round(a.nfe / per)),
                          sampler=sampler, seed=a.seed, batch=a.batch, device=dev,
                          space=sp, **extra)
    acc = (C.predict(clf, x.to(dev)) == y.to(dev)).float().mean().item() * 100
    return acc, st


def main(a):
    dev = torch.device(a.device); cuda_setup()
    rows, cache = [], {}
    for ds, space, dtag, ftag in PAIRS:
        if a.dataset and ds not in a.dataset:
            continue
        if ds not in cache:
            cache[ds] = C.get(ds, dev)[0]
        clf = cache[ds]
        print(f"\n=== {ds} · {space}")
        for label, tag, samp, extra in [
                ("Diffusion 결정론(DDIM)", dtag, "ddim", {}),
                ("Diffusion 확률(DDPM, eta=1)", dtag, "ddpm", {}),
                ("Flow 결정론(Euler)", ftag, "euler", {}),
                (f"Flow 확률(churn={a.churn:g}, 평균맞춤)", ftag, "euler_sde",
                 dict(churn=a.churn)),
                (f"Flow 확률(churn={a.churn2:g}, 중앙값맞춤)", ftag, "euler_sde",
                 dict(churn=a.churn2))]:
            acc, st = run(tag, ds, samp, a, dev, clf, **extra)
            rows.append(dict(dataset=ds, space=space, 설정=label, 정확도=round(acc, 2),
                             nfe=st["nfe"]))
            print(f"  {label:34s} {acc:6.2f}%   (NFE {st['nfe']})")
    t = pd.DataFrame(rows)
    out = f"{HERE}/results/sampler_match.csv"
    t.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n저장: results/sampler_match.csv ({len(t)}줄)")

    print("\n=== 확률적 샘플러에서 두 방법의 차이 (|Diffusion − Flow|) ===")
    for (ds, space), g in t.groupby(["dataset", "space"], sort=False):
        d = g[g.설정.str.startswith("Diffusion 확률")].정확도.iloc[0]
        for lab in ["평균맞춤", "중앙값맞춤"]:
            f_ = g[g.설정.str.contains(lab)].정확도.iloc[0]
            print(f"  {ds:8s} {space:12s} {lab:8s}: Diffusion {d:.2f}% vs Flow {f_:.2f}% "
                  f"→ 차이 {abs(d - f_):.2f}%p")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", nargs="*")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--nfe", type=int, default=100)
    p.add_argument("--churn", type=float, default=0.613, help="확산 eta=1 의 평균 주입량과 동일")
    p.add_argument("--churn2", type=float, default=0.760, help="중앙값 기준")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
