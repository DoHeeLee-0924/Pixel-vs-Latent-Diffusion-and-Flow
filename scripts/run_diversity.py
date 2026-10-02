#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""생성물의 다양성을 잰다 — center guidance(λ)가 정확도를 얻는 대가를 드러낸다.

왜 필요한가
-----------
λ=6 은 "예측한 최종 지점이 클래스 중심에서 멀면 벌점" 이다. 정의상 샘플을 중심으로
당기므로 **다양성을 깎을 수밖에 없다**. 실제로 UMAP 2차원에서는 분포 면적이 1/6 로
줄어든 적이 있다. 정확도만 보고하면 이 대가가 숨는다.

또 하나 — 분류 정확도는 **같은 그림만 반복해도 100% 가 나온다**. 그래서 정확도와
다양성은 반드시 같이 봐야 한다.

재는 것 (전부 분류기 특징공간에서, 클래스별로 계산 후 평균)
    유효표본수   Vendi score. "실질적으로 서로 다른 샘플이 몇 개인가".
                 N 장을 만들어도 다 같으면 1, 전부 다르면 N.
    퍼짐비       생성물끼리의 평균 거리 / 실제끼리의 평균 거리. 1 이면 실제만큼 퍼졌다.
    coverage     실제 샘플 중 "근처에 생성물이 있는" 비율. 모드 누락을 잡는다.
    최근접비     생성물→실제 최단거리 / 실제→실제 최단거리.
                 1 보다 훨씬 작으면 **원본을 베낀 것**이고, 크면 실제 분포 밖이다.

  python3 run_diversity.py --dataset mnist
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, torch
from sklearn.neighbors import NearestNeighbors

import run_baseline_vs_umap as B
import run_reducer_sweep as RS

dev = B.device
SAMP = f"{B.ROOT}/eval_cache/samples"
OUT_T = os.environ.get("OUT_CSV", f"{B.RESULT}/diversity_{{}}.csv")
K_NN = int(os.environ.get("K_NN", 5))


def log(m): print(m, flush=True)


def featurizer(ds):
    """분류기의 마지막 은닉층 특징. 픽셀 거리보다 의미 있는 공간이다."""
    if ds == "mnist":
        net = B.clf
    else:
        import run_fashion_pipeline as FP
        net = FP.SmallCNN().to(dev)
        net.load_state_dict(torch.load(f"{B.SAVE}/clf_fashion.pt", map_location=dev))
    net.eval()
    feats = {}
    h = None
    # 마지막 Linear 직전 출력을 뽑는다
    lins = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
    target = lins[-1]

    def hook(_m, inp, _o): feats["z"] = inp[0].detach()
    h = target.register_forward_hook(hook)

    @torch.no_grad()
    def f(im):
        out = []
        for i in range(0, len(im), 512):
            x = torch.as_tensor(np.asarray(im[i:i+512], dtype=np.float32)).to(dev).view(-1, 1, 28, 28)
            net(x); out.append(feats["z"].float().cpu().numpy())
        return np.concatenate(out)
    return f, h


def vendi(F, sigma=None):
    """유효표본수 — 유사도행렬 고윳값의 엔트로피 지수. 다 같으면 1, 전부 다르면 N."""
    F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    n = len(F)
    S = F @ F.T
    S = (S + 1.0) / 2.0                      # [0,1] 로
    K = S / n
    w = np.linalg.eigvalsh(K)
    w = w[w > 1e-12]
    return float(np.exp(-(w * np.log(w)).sum()))


def metrics(Fg, Fr, k=K_NN):
    """생성 특징 Fg 와 실제 특징 Fr 을 비교한다."""
    def mean_pdist(A):
        m = min(len(A), 400)
        idx = np.random.default_rng(0).choice(len(A), m, replace=False)
        D = np.linalg.norm(A[idx][:, None] - A[idx][None], axis=-1)
        return float(D[np.triu_indices(m, 1)].mean())

    spread = mean_pdist(Fg) / max(mean_pdist(Fr), 1e-9)

    nn_r = NearestNeighbors(n_neighbors=k+1).fit(Fr)
    d_rr, _ = nn_r.kneighbors(Fr)
    radii = d_rr[:, k]                                   # 각 실제점의 k-NN 반경
    d_rg, _ = NearestNeighbors(n_neighbors=1).fit(Fg).kneighbors(Fr)
    coverage = float((d_rg[:, 0] <= radii).mean())        # 모드 누락 탐지

    d_gr, _ = nn_r.kneighbors(Fg)                         # 생성물→실제 최단거리
    nn_ratio = float(d_gr[:, 0].mean() / max(d_rr[:, 1].mean(), 1e-9))
    return spread, coverage, nn_ratio


def main(a):
    X, y, _ = RS.load(a.dataset)
    feat, hook = featurizer(a.dataset)
    Fr_all = feat(X[:12000]); yr = y[:12000]

    def score(imgs, ys, tag):
        """한 조건의 지표. 클래스별로 재고 평균낸다."""
        Fg_all = feat(imgs)
        vs, sp, cv, nr = [], [], [], []
        for c in range(10):
            Fg, Fr = Fg_all[ys == c], Fr_all[yr == c]
            if len(Fg) < 10 or len(Fr) < 10: continue
            vs.append(vendi(Fg) / max(vendi(Fr[:len(Fg)]), 1e-9))
            s_, c_, n_ = metrics(Fg, Fr)
            sp.append(s_); cv.append(c_); nr.append(n_)
        return dict(유효표본비=round(float(np.mean(vs)), 3), 퍼짐비=round(float(np.mean(sp)), 3),
                    coverage=round(float(np.mean(cv)), 3), 최근접비=round(float(np.mean(nr)), 3))

    rows = []
    for f in sorted(glob.glob(f"{SAMP}/full_{a.dataset}_*.npz")):
        m = re.match(rf"full_{a.dataset}_(.+)_k(\d+)_lam([\d.]+)_seed(\d+)\.npz", os.path.basename(f))
        if not m: continue
        method, k, lam, seed = m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4))
        z = np.load(f); imgs = z["imgs"].astype(np.float32); ys = z["ys"]
        Fg_all = feat(imgs)
        vs, sp, cv, nr = [], [], [], []
        n_min = min((ys == c).sum() for c in range(10))
        if n_min < 50:      # 클래스당 50장 미만이면 다양성 추정이 의미 없다
            log(f"  [SKIP] {method} λ={lam:g} seed={seed} — 클래스당 {n_min}장뿐 (50장 필요)")
            continue
        for c in range(10):
            Fg, Fr = Fg_all[ys == c], Fr_all[yr == c]
            if len(Fg) < 10 or len(Fr) < 10: continue
            vs.append(vendi(Fg) / max(vendi(Fr[:len(Fg)]), 1e-9))   # 실제 대비 비율
            s_, c_, n_ = metrics(Fg, Fr)
            sp.append(s_); cv.append(c_); nr.append(n_)
        rows.append(dict(dataset=a.dataset, method=method, k=k, lam=lam, seed=seed, n=len(imgs),
                         유효표본비=round(float(np.mean(vs)), 3),
                         퍼짐비=round(float(np.mean(sp)), 3),
                         coverage=round(float(np.mean(cv)), 3),
                         최근접비=round(float(np.mean(nr)), 3)))
        log(f"  {method:12s} λ={lam:g} seed={seed}  유효표본비 {rows[-1]['유효표본비']:.3f}  "
            f"퍼짐비 {rows[-1]['퍼짐비']:.3f}  coverage {rows[-1]['coverage']:.3f}  "
            f"최근접비 {rows[-1]['최근접비']:.3f}")
    # ── 대조군: 실제 이미지를 "생성물" 자리에 넣는다. 모든 지표의 기준선이 된다.
    #    특히 coverage 는 표본수 비율 때문에 1 이 될 수 없다 (2000장으로 12000장을 못 덮는다).
    #    이 값과 비교해야 생성물의 coverage 를 해석할 수 있다.
    if rows:
        n_per = rows[0]["n"] // 10
        rng = np.random.default_rng(1)
        pool = np.arange(20000, len(X))                     # 참조군(앞 12000장)과 겹치지 않게
        sel = np.concatenate([rng.choice(pool[y[pool] == c], min(n_per, int((y[pool] == c).sum())),
                                         replace=False) for c in range(10)])
        ctrl = score(X[sel], y[sel], "real")
        rows.append(dict(dataset=a.dataset, method="★실제데이터(대조군)", k=0, lam=0.0, seed=-1,
                         n=len(sel), **ctrl))
        log(f"\n  ★실제데이터(대조군)      유효표본비 {ctrl['유효표본비']:.3f}  퍼짐비 {ctrl['퍼짐비']:.3f}  "
            f"coverage {ctrl['coverage']:.3f}  최근접비 {ctrl['최근접비']:.3f}")
        log("   → 위 대조군이 각 지표의 '실제 분포만큼 다양함' 기준선이다.")
    hook.remove()
    if not rows:
        log(f"[{a.dataset}] full_*.npz 없음 — run_final_comparison.py 를 다시 돌려야 한다"); return
    d = pd.DataFrame(rows)
    out = OUT_T.format(a.dataset)
    d.to_csv(out, index=False, encoding="utf-8-sig")
    log(f"\n저장: {out}")
    log(d.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    main(ap.parse_args())
