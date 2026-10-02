#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CIFAR 생성물의 FID·다양성 — 정확도가 못 보는 축.

MNIST/Fashion 에서 드러난 것이 CIFAR 에서도 성립하는지 본다.
    · 분류 정확도 1위가 FID 꼴찌일 수 있다 (λ=6 이 그랬다).
    · CFG 는 λ 와 같은 손잡이다 — 정확도를 사고 다양성을 판다.
그래서 CFG 를 켠 87~89% 가 진짜 좋은 그림인지, 분류기만 속인 것인지 갈라야 한다.

run_fid.py / run_diversity.py 는 28x28 흑백 전용이라 여기서 32x32 RGB 로 다시 쓴다.
특징공간은 run_cifar_speed.Probe 와 같은 ViT-B/16 SWAG 를 쓴다 — 정확도를 잰 자와
품질을 재는 자가 같아야 두 축을 나란히 놓을 수 있다.

  python3 run_cifar_quality.py
"""
import glob, os, re
import numpy as np, pandas as pd, torch
from scipy import linalg
from sklearn.neighbors import NearestNeighbors

import run_cifar_speed as C

dev = C.dev
SAMP = f"{C.ROOT}/eval_cache/samples"
OUT = os.environ.get("OUT_CSV", f"{C.RESULT}/cifar_quality.csv")
K_NN = int(os.environ.get("K_NN", 5))


def log(m): print(m, flush=True)


def frechet(m1, s1, m2, s2, eps=1e-6):
    diff = m1 - m2
    cov, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(cov).all():
        cov = linalg.sqrtm((s1 + np.eye(len(s1)) * eps).dot(s2 + np.eye(len(s2)) * eps))
    if np.iscomplexobj(cov): cov = cov.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(cov))


def stats(F_): return F_.mean(0), np.cov(F_, rowvar=False)


def vendi(F_):
    F_ = F_ / np.maximum(np.linalg.norm(F_, axis=1, keepdims=True), 1e-9)
    n = len(F_); K = ((F_ @ F_.T) + 1) / 2 / n
    w = np.linalg.eigvalsh(K); w = w[w > 1e-12]
    return float(np.exp(-(w * np.log(w)).sum()))


def divmetrics(Fg, Fr, k=K_NN):
    def mpd(A):
        m = min(len(A), 400)
        i = np.random.default_rng(0).choice(len(A), m, replace=False)
        D = np.linalg.norm(A[i][:, None] - A[i][None], axis=-1)
        return float(D[np.triu_indices(m, 1)].mean())
    spread = mpd(Fg) / max(mpd(Fr), 1e-9)
    nn_r = NearestNeighbors(n_neighbors=k + 1).fit(Fr)
    d_rr, _ = nn_r.kneighbors(Fr)
    d_rg, _ = NearestNeighbors(n_neighbors=1).fit(Fg).kneighbors(Fr)
    coverage = float((d_rg[:, 0] <= d_rr[:, k]).mean())
    d_gr, _ = nn_r.kneighbors(Fg)
    return spread, coverage, float(d_gr[:, 0].mean() / max(d_rr[:, 1].mean(), 1e-9))


def main():
    x, y = C.load_cifar() if hasattr(C, "load_cifar") else (None, None)
    if x is None:                              # 스크립트가 함수를 안 내주면 직접 읽는다
        from torchvision import datasets
        d = datasets.CIFAR10(C.DATA, train=True, download=True)
        x = (d.data.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
        y = np.array(d.targets)
    log(f"[데이터] CIFAR-10 {x.shape}")

    probe = C.Probe(x, y)                      # 정확도를 잰 것과 같은 특징공간
    files = sorted(glob.glob(f"{SAMP}/full_cifar_*.npz"))
    if not files:
        log("생성물 없음 — run_cifar_speed.py 를 TAG 를 주고 돌려야 한다"); return

    n_ref = 12000
    Fr = probe.feats(torch.tensor(x[:n_ref])); yr = y[:n_ref]
    mr, sr = stats(Fr)

    rows = []
    for f in files:
        tag = re.match(r"full_cifar_(.+)\.npz", os.path.basename(f)).group(1)
        z = np.load(f); imgs = z["imgs"].astype(np.float32); ys = z["ys"]
        Fg = probe.feats(torch.tensor(imgs))
        acc = float((probe.lr.predict(Fg) == ys).mean() * 100)
        fid = frechet(*stats(Fg), mr, sr)
        vs, sp, cv, nr = [], [], [], []
        for c in range(10):
            a_, b_ = Fg[ys == c], Fr[yr == c]
            if len(a_) < 10 or len(b_) < 10: continue
            vs.append(vendi(a_) / max(vendi(b_[:len(a_)]), 1e-9))
            s_, c_, n_ = divmetrics(a_, b_); sp.append(s_); cv.append(c_); nr.append(n_)
        rows.append(dict(tag=tag, n=len(imgs), 정확도=round(acc, 2), FID=round(fid, 2),
                         유효표본비=round(float(np.mean(vs)), 3), 퍼짐비=round(float(np.mean(sp)), 3),
                         coverage=round(float(np.mean(cv)), 3), 최근접비=round(float(np.mean(nr)), 3)))
        log(f"  {tag:12s} 정확도 {acc:5.1f}%  FID {fid:7.2f}  퍼짐비 {rows[-1]['퍼짐비']:.3f}  "
            f"coverage {rows[-1]['coverage']:.3f}")

    # 대조군 — 실제 데이터. FID 는 이 표본수에서 0 이 될 수 없다.
    n = rows[0]["n"]
    rng = np.random.default_rng(1); pool = np.arange(20000, len(x))
    sel = np.concatenate([rng.choice(pool[y[pool] == c], n // 10, replace=False) for c in range(10)])
    Fc = probe.feats(torch.tensor(x[sel])); yc = y[sel]
    vs, sp, cv, nr = [], [], [], []
    for c in range(10):
        a_, b_ = Fc[yc == c], Fr[yr == c]
        vs.append(vendi(a_) / max(vendi(b_[:len(a_)]), 1e-9))
        s_, c_, n_ = divmetrics(a_, b_); sp.append(s_); cv.append(c_); nr.append(n_)
    rows.append(dict(tag="★실제데이터(바닥값)", n=len(sel),
                     정확도=round(float((probe.lr.predict(Fc) == yc).mean() * 100), 2),
                     FID=round(frechet(*stats(Fc), mr, sr), 2),
                     유효표본비=round(float(np.mean(vs)), 3), 퍼짐비=round(float(np.mean(sp)), 3),
                     coverage=round(float(np.mean(cv)), 3), 최근접비=round(float(np.mean(nr)), 3)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False, encoding="utf-8-sig")
    log(f"\n저장: {OUT}\n"); log(d.to_string(index=False))


if __name__ == "__main__":
    main()
