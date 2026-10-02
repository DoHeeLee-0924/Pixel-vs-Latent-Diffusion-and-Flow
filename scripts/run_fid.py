#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FID — 분류 정확도가 못 보는 '그림 품질' 을 잰다.

왜 필요한가
-----------
이 프로젝트의 "정확도" 는 전부 **분류기가 맞히는 비율**이다. 그런데 생성물을 눈으로 보면
픽셀 baseline 은 선명하지만 계조가 포화되고, 잠재 쪽은 매끄럽지만 흐리다.
분류기는 흐린 것에 관대하고 포화·노이즈에 민감하므로, 지금 순위가 지각 품질과
어긋날 수 있다. 그걸 확인하지 않으면 주장을 "분류 정확도" 로 한정해야 한다.

두 가지 특징공간에서 잰다
    FID_inception  ImageNet Inception-V3 pool3(2048d). 문헌과 비교 가능한 표준.
                   다만 28x28 흑백을 299x299 RGB 로 늘려 넣는 것이라 이 도메인에는
                   과하게 일반적이다.
    FID_domain     이 데이터로 학습한 분류기의 마지막 은닉층. 도메인에 맞지만
                   문헌 비교는 안 된다.
    → 둘이 같은 순위를 주면 결론이 단단하고, 어긋나면 그 사실 자체를 보고한다.

★ 표본수 주의
    FID 는 표본이 적으면 위로 편향된다. 여기서는 조건당 2000장뿐이라
    **절대값을 문헌과 비교하면 안 된다.** 모든 조건에 같은 N 을 쓰므로
    조건 간 비교는 유효하다. 그리고 실제 데이터끼리의 FID(대조군)를 같이 내서
    그 표본수에서의 **바닥값**을 보여준다.

  python3 run_fid.py --dataset mnist
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from scipy import linalg
from torchvision import models

import run_baseline_vs_umap as B
import run_reducer_sweep as RS

dev = B.device
SAMP = f"{B.ROOT}/eval_cache/samples"
N_REAL = int(os.environ.get("N_REAL", 12000))


def log(m): print(m, flush=True)


def frechet(m1, s1, m2, s2, eps=1e-6):
    diff = m1 - m2
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():                 # 특이행렬 보정
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def stats(F_):
    return F_.mean(0), np.cov(F_, rowvar=False)


def inception_feats():
    net = models.inception_v3(weights="IMAGENET1K_V1", aux_logits=True)
    net.fc = torch.nn.Identity()
    net = net.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def f(im, bs=64):
        out = []
        for i in range(0, len(im), bs):
            x = torch.as_tensor(np.asarray(im[i:i+bs], dtype=np.float32)).to(dev).view(-1, 1, 28, 28)
            x = x.repeat(1, 3, 1, 1)                                    # 흑백 → RGB
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            out.append(net((x - mean) / std).float().cpu().numpy())
        return np.concatenate(out)
    return f


def domain_feats(ds):
    if ds == "mnist":
        net = B.clf
    else:
        import run_fashion_pipeline as FP
        net = FP.SmallCNN().to(dev)
        net.load_state_dict(torch.load(f"{B.SAVE}/clf_fashion.pt", map_location=dev))
    net.eval()
    store = {}
    target = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
    h = target.register_forward_hook(lambda _m, inp, _o: store.__setitem__("z", inp[0].detach()))

    @torch.no_grad()
    def f(im):
        out = []
        for i in range(0, len(im), 512):
            x = torch.as_tensor(np.asarray(im[i:i+512], dtype=np.float32)).to(dev).view(-1, 1, 28, 28)
            net(x); out.append(store["z"].float().cpu().numpy())
        return np.concatenate(out)
    return f, h


def main(a):
    X, y, _ = RS.load(a.dataset)
    files = sorted(glob.glob(f"{SAMP}/full_{a.dataset}_*.npz"))
    if not files:
        log(f"[{a.dataset}] full_*.npz 없음"); return

    log("[특징 추출기 준비] Inception-V3 + 도메인 분류기")
    fi = inception_feats()
    fd, hook = domain_feats(a.dataset)

    Xr = X[:N_REAL]
    log(f"[참조군] 실제 {len(Xr)}장 특징 추출 중 ...")
    Ri, Rd = fi(Xr), fd(Xr)
    mi, si = stats(Ri); md, sd_ = stats(Rd)

    rows = []
    for f in files:
        m = re.match(rf"full_{a.dataset}_(.+)_k(\d+)_lam([\d.]+)_seed(\d+)\.npz", os.path.basename(f))
        if not m: continue
        method, k, lam, seed = m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4))
        z = np.load(f); imgs = z["imgs"].astype(np.float32)
        Gi, Gd = fi(imgs), fd(imgs)
        fid_i = frechet(*stats(Gi), mi, si)
        fid_d = frechet(*stats(Gd), md, sd_)
        rows.append(dict(dataset=a.dataset, method=method, k=k, lam=lam, seed=seed, n=len(imgs),
                         FID_inception=round(fid_i, 2), FID_domain=round(fid_d, 3)))
        log(f"  {method:12s} λ={lam:g} seed={seed}  FID_inception {fid_i:8.2f}   FID_domain {fid_d:7.3f}")

    # ── 대조군: 실제 데이터끼리. 이 표본수에서의 바닥값이다 (0 이 아니다).
    if rows:
        n = rows[0]["n"]
        rng = np.random.default_rng(1)
        pool = np.arange(20000, len(X))
        sel = rng.choice(pool, min(n, len(pool)), replace=False)
        Ci, Cd = fi(X[sel]), fd(X[sel])
        rows.append(dict(dataset=a.dataset, method="★실제데이터(바닥값)", k=0, lam=0.0, seed=-1, n=len(sel),
                         FID_inception=round(frechet(*stats(Ci), mi, si), 2),
                         FID_domain=round(frechet(*stats(Cd), md, sd_), 3)))
        log(f"\n  ★실제데이터(바닥값)  FID_inception {rows[-1]['FID_inception']:8.2f}   "
            f"FID_domain {rows[-1]['FID_domain']:7.3f}")
        log(f"   → 표본 {n}장에서 FID 는 0 이 될 수 없다. 위 값이 이 조건의 바닥이다.")
    hook.remove()

    d = pd.DataFrame(rows)
    out = f"{B.RESULT}/fid_{a.dataset}.csv"
    d.to_csv(out, index=False, encoding="utf-8-sig")
    log(f"\n저장: {out}")
    log(d.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    main(ap.parse_args())
