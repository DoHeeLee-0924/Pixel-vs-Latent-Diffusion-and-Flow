#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""생성 이미지를 **분류 결과별로** 추려 저장한다 → figures/samples/<tag>.npz

세 갈래로 나눈다 (evalcnn.py 와 같은 규약):
  맞음     pred == 목표 클래스 · conf >= 임계
  틀림     pred != 목표 클래스 · conf >= 임계
  unknown  conf <  임계            (맞고 틀리고를 떠나 "자신 없음")

임계값은 **실제 테스트셋 max-softmax 의 하위 5%** 라 실제 데이터의 unknown 이
정의상 5% 다. 그래서 생성물의 unknown 이 그보다 얼마나 높은지를 바로 읽는다.

★ 표본은 **무작위**로 뽑는다 (층화추출하지 않는다). 그래야 그림에 보이는 맞음/틀림/
   unknown 의 섞임이 실제 비율 그대로다. 전체 비율은 npz 의 `frac` 에도 넣는다.
"""
import argparse, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Generate_Model"))
sys.path.insert(0, HERE)
from gm import classifier as C, data as D, sampling as S          # noqa: E402
from gm.utils import cuda_setup, load_ckpt                        # noqa: E402
from eval_baseline import rebuild                                 # noqa: E402
from evalcnn import softmax_max, thresholds, space_label          # noqa: E402

OUT = os.path.join(HERE, "figures", "samples")


def run(ckpt, sampler=None, churn=None, n=2000, nfe=100, keep=12, seed=0,
        device="cuda", force=False):
    dev = torch.device(device)
    ck = load_ckpt(ckpt, dev); cfg = ck["cfg"]; ds = cfg["dataset"]
    kind, sname, comp = space_label(cfg)
    tag = f"{cfg['name']}_s{ck['step']}"
    os.makedirs(OUT, exist_ok=True)
    p_out = os.path.join(OUT, f"{tag}.npz")
    if os.path.exists(p_out) and not force:
        print(f"  건너뜀(이미 있음) {tag}"); return p_out

    clf, _ = C.get(ds, dev)
    thr, *_ = thresholds(clf, ds, dev, 0.05)
    net, method, space = rebuild(cfg, dev)
    # ★ rebuild 는 **구조만** 만든다. 가중치는 따로 실어야 한다 (evalcnn.py:152 와 동일).
    #   이 줄을 빼면 학습 안 된 망으로 생성해 정확도가 무작위(≈10%)로 나온다.
    net.load_state_dict(ck["ema"]); net.eval()
    sp = sampler or S.DEFAULT_SAMPLER[cfg["method"]]
    steps = max(1, round(nfe / S.ORDER[sp]))
    extra = {"churn": churn} if (churn is not None and sp == "euler_sde") else {}
    x, y, _ = S.generate(net, method, n, ds, w=1.0, steps=steps, sampler=sp,
                         seed=seed, batch=500, device=dev, space=space, **extra)
    pred, conf = softmax_max(clf, x, dev)

    unk = conf < thr
    ok = (pred == y) & ~unk
    bad = (pred != y) & ~unk
    frac = np.array([ok.float().mean(), bad.float().mean(), unk.float().mean()]) * 100

    # ★ 무작위 추출. 생성 순서는 클래스별로 묶여 있으므로 반드시 섞어야 한다.
    g = torch.Generator().manual_seed(seed)
    sel = torch.randperm(len(y), generator=g)[:keep]
    cat = torch.zeros(len(sel), dtype=torch.long)
    cat[bad[sel]] = 1
    cat[unk[sel]] = 2

    np.savez_compressed(
        p_out, img=x[sel].numpy().astype(np.uint8), true=y[sel].numpy(),
        pred=pred[sel].numpy(), conf=conf[sel].numpy(), cat=cat.numpy(),
        frac=frac, thr=thr, dataset=ds, space=sname, kind=kind,
        method=cfg["method"], sampler=sp, comp=comp, step=ck["step"])
    print(f"  {tag:52s} 맞음 {frac[0]:5.1f}% · 틀림 {frac[1]:5.1f}% · unknown {frac[2]:5.1f}%")
    return p_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--sampler"); ap.add_argument("--churn", type=float)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--keep", type=int, default=12, help="무작위로 뽑아 저장할 장수")
    ap.add_argument("--nfe", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cuda_setup()
    for c in a.ckpts:
        try:
            run(c, a.sampler, a.churn, a.n, a.nfe, a.keep, force=a.force)
        except Exception as e:
            print(f"  !! {os.path.basename(c)}: {type(e).__name__}: {e}")
