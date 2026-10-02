#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UMAP 디코더 v2 — 분류기 일치 손실(KL) 추가.

v1 의 실패 진단
--------------
v1 은 픽셀 MSE 만으로 학습했다. 그런데 최종 지표는 픽셀이 아니라
`clf(디코드결과)` 의 판정이다. **최적화 대상과 측정 대상이 달랐다.**

증거: 모든 밴드에서 unknown_fast > unknown_ref (70-90%: 38.5→47.5,
90-100%: 46.4→57.9). 틀린 숫자로 본 게 아니라 확신을 못 갖는 것 —
MSE 회귀 특유의 흐림으로 softmax confidence 가 0.80 임계를 못 넘긴다.

v2 의 처방
---------
    loss = w_mse * MSE(dec(z), x_true) + w_kl * KL( p_dec || p_ref )

`p_ref = softmax(clf(x_true))` 는 미리 계산해 둔다(교사 판정).
분류기는 고정이지만 입력을 통해 gradient 가 디코더로 흘러간다.

절차
----
1. 66,000 학습쌍 로드 + 교사 판정 사전계산
2. w_kl 여러 값으로 디코더 학습 (GPU, 각 2~3분)
3. **held-out 쌍으로 저렴한 1차 선별** — x_true 가 이미 있으므로
   UMAP 호출 없이 분류 일치율을 잴 수 있다 (공짜)
4. 최고 후보만 본 검증(UMAP 호출 필요, ~23분) 수행
5. 판정

사용법:
    nohup python3 -u train_decoder_v2_kl.py > logs/decoder_v2.log 2>&1 &
"""
import glob
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/ 상위 = 프로젝트 루트
SAVE_PATH = os.path.join(ROOT, "saved_models")
PAIR_DIR = os.path.join(ROOT, "eval_cache", "umap_decoder_pairs")
RESULT_DIR = os.path.join(ROOT, "experiment_results")
CLF_PATH = os.path.join(SAVE_PATH, "clf_unknown.pt")
UMAP_MODEL_PATH = os.path.join(SAVE_PATH, "umap_model.joblib")

EXPERIMENT_NAME = "UMAPDecoder_v2_kl"
RESULT_CSV = os.path.join(RESULT_DIR, f"{EXPERIMENT_NAME}_validation.csv")
SWEEP_CSV = os.path.join(RESULT_DIR, f"{EXPERIMENT_NAME}_sweep.csv")

# v1 과 동일한 구조 (변인을 손실 함수 하나로 한정)
USE_FOURIER, FOURIER_DIM, FOURIER_SCALE = True, 128, 8.0
HIDDEN, N_LAYERS = 1024, 4
EPOCHS, BATCH, LR = 200, 1024, 1e-3
VAL_FRACTION = 0.1
UNKNOWN_THRESHOLD = 0.80

# KL 가중치 sweep. 0.0 은 v1 재현(대조군).
W_KL_LIST = [0.0, 0.05, 0.2, 1.0]
W_MSE = 1.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(m):
    print(m, flush=True)


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------
class MNISTClassifierWithUnknown(nn.Module):
    def __init__(self, out_dim=11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class FourierFeatures(nn.Module):
    def __init__(self, in_dim=2, n_freq=FOURIER_DIM, scale=FOURIER_SCALE):
        super().__init__()
        self.register_buffer("B", torch.randn(in_dim, n_freq) * scale)

    def forward(self, z):
        proj = 2 * math.pi * z @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class UMAPDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.ff = FourierFeatures() if USE_FOURIER else None
        d = 2 * FOURIER_DIM if USE_FOURIER else 2
        layers = [nn.Linear(d, HIDDEN), nn.SiLU()]
        for _ in range(N_LAYERS - 1):
            layers += [nn.Linear(HIDDEN, HIDDEN), nn.SiLU()]
        layers += [nn.Linear(HIDDEN, 784)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        h = self.ff(z) if self.ff is not None else z
        return torch.sigmoid(self.net(h))


# ------------------------------------------------------------------
log("=" * 70)
log("데이터 및 분류기 로드")
Z_train = np.load(f"{SAVE_PATH}/Z_train.npy")
y_train = np.load(f"{SAVE_PATH}/y_train.npy")
z_mu = np.load(f"{SAVE_PATH}/z_mu.npy")
z_std = np.load(f"{SAVE_PATH}/z_std.npy")

clf = MNISTClassifierWithUnknown().to(device)
_ck = torch.load(CLF_PATH, map_location=device)
if isinstance(_ck, dict) and "model_state_dict" in _ck:
    _ck = _ck["model_state_dict"]
clf.load_state_dict(_ck)
clf.eval()
for p in clf.parameters():
    p.requires_grad = False        # 파라미터는 고정, 입력 gradient 는 흐른다

zs, xs = [], []
for f in sorted(glob.glob(os.path.join(PAIR_DIR, "*.npz"))):
    with np.load(f) as d:
        zs.append(d["z"]); xs.append(d["x"])
Z_pair = np.concatenate(zs); X_pair = np.concatenate(xs)
Zw_pair = ((Z_pair - z_mu) / z_std).astype(np.float32)
log(f"학습쌍: {len(Z_pair):,}")

rng = np.random.default_rng(0)
perm = rng.permutation(len(Zw_pair))
n_val = int(len(perm) * VAL_FRACTION)
val_idx, train_idx = perm[:n_val], perm[n_val:]

Zw_tr = torch.tensor(Zw_pair[train_idx])
X_tr = torch.tensor(X_pair[train_idx])
Zw_va = torch.tensor(Zw_pair[val_idx]).to(device)
X_va = torch.tensor(X_pair[val_idx]).to(device)
log(f"train {len(Zw_tr):,} / val {len(Zw_va):,}")


@torch.no_grad()
def teacher_probs(x01_flat, batch=4096):
    """clf(x_true) 의 softmax. 학습 중 매번 계산하지 않도록 미리 구해둔다."""
    out = []
    for i in range(0, len(x01_flat), batch):
        xb = x01_flat[i:i + batch].to(device).view(-1, 1, 28, 28)
        out.append(torch.softmax(clf(xb), dim=1).cpu())
    return torch.cat(out)


t0 = time.time()
P_tr = teacher_probs(X_tr)
P_va = teacher_probs(X_va.cpu())
log(f"교사 판정 사전계산 완료 ({time.time()-t0:.1f}s)")


def labels_from_probs(p):
    conf, pred = p[:, :10].max(dim=1)
    return torch.where(conf >= UNKNOWN_THRESHOLD, pred, torch.full_like(pred, 10)), conf


# held-out 쌍의 밴드(중심으로부터의 거리 분위수) — 1차 선별 리포트용
def band_of(z_orig):
    """가장 가까운 클래스 중심 기준 분위수."""
    cents = np.stack([Z_train[y_train == d].mean(axis=0) for d in range(10)])
    dist = np.linalg.norm(z_orig[:, None, :] - cents[None, :, :], axis=2)
    near = dist.argmin(axis=1)
    out = np.empty(len(z_orig))
    for d in range(10):
        m = near == d
        if not m.any():
            continue
        P = Z_train[y_train == d]
        D = np.sort(np.linalg.norm(P - P.mean(axis=0), axis=1))
        out[m] = np.searchsorted(D, dist[m, d]) / len(D)
    return out


band_va = band_of(Z_pair[val_idx])
P_va_gpu = P_va.to(device)
pred_ref_va, _ = labels_from_probs(P_va_gpu)


def train_one(w_kl, tag):
    set_seed(0)
    dec = UMAPDecoder().to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ds = torch.utils.data.TensorDataset(Zw_tr, X_tr, P_tr)
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True,
                                     num_workers=0, pin_memory=True)
    path = os.path.join(SAVE_PATH, f"{EXPERIMENT_NAME}_{tag}.pt")
    best, t0 = float("inf"), time.time()

    for ep in range(1, EPOCHS + 1):
        dec.train()
        tot_m = tot_k = 0.0
        for zb, xb, pb in dl:
            zb = zb.to(device, non_blocking=True)
            xb = xb.to(device, non_blocking=True)
            xh = dec(zb)
            l_mse = F.mse_loss(xh, xb)

            if w_kl > 0:
                pb = pb.to(device, non_blocking=True)
                logp = F.log_softmax(clf(xh.view(-1, 1, 28, 28)), dim=1)
                l_kl = F.kl_div(logp, pb, reduction="batchmean")
            else:
                l_kl = torch.zeros((), device=device)

            loss = W_MSE * l_mse + w_kl * l_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_m += l_mse.item() * len(zb)
            tot_k += float(l_kl) * len(zb)
        sched.step()

        dec.eval()
        with torch.no_grad():
            vm = F.mse_loss(dec(Zw_va), X_va).item()
        if vm < best:
            best = vm
            torch.save(dec.state_dict(), path)

        if ep % 50 == 0:
            log(f"    ep {ep:>4} | mse {tot_m/len(ds):.5f} | kl {tot_k/len(ds):.5f} "
                f"| val_mse {vm:.5f} | {time.time()-t0:.0f}s")

    dec.load_state_dict(torch.load(path, map_location=device))
    dec.eval()
    return dec, path, best


@torch.no_grad()
def cheap_eval(dec):
    """held-out 쌍으로 UMAP 호출 없이 분류 일치율을 잰다 (x_true 가 이미 있음)."""
    xh = dec(Zw_va)
    p_dec = torch.softmax(clf(xh.view(-1, 1, 28, 28)), dim=1)
    pred_fast, _ = labels_from_probs(p_dec)
    agree = (pred_fast == pred_ref_va).float().cpu().numpy()
    unk_ref = (pred_ref_va == 10).float().mean().item() * 100
    unk_fast = (pred_fast == 10).float().mean().item() * 100
    res = {"agree_all": agree.mean() * 100,
           "unknown_ref": unk_ref, "unknown_fast": unk_fast,
           "unknown_diff": unk_fast - unk_ref}
    bins = [0, .2, .3, .5, .7, .9, 1.0, np.inf]
    labs = ["~20%", "20-30%", "30-50%", "50-70%", "70-90%", "90-100%", "밖"]
    b = pd.cut(band_va, bins=bins, labels=labs, include_lowest=True)
    per = pd.DataFrame({"band": b, "agree": agree}).groupby(
        "band", observed=True).agree.agg(["size", "mean"])
    per["mean"] = (per["mean"] * 100).round(2)
    res["_per_band"] = per
    outer = agree[band_va > 0.9]
    res["agree_outer"] = outer.mean() * 100 if len(outer) else float("nan")
    return res


log("\n" + "=" * 70)
log("1단계 — w_kl sweep + 저렴한 1차 선별 (UMAP 호출 없음)")
rows = []
for w in W_KL_LIST:
    tag = f"wkl{str(w).replace('.', 'p')}"
    log(f"\n  --- w_kl = {w} ({tag}) ---")
    dec, path, best_mse = train_one(w, tag)
    r = cheap_eval(dec)
    log(f"    val_mse {best_mse:.5f} | 일치율 {r['agree_all']:.2f}% "
        f"| 최외곽 {r['agree_outer']:.2f}% | unknown {r['unknown_ref']:.2f}"
        f" -> {r['unknown_fast']:.2f} ({r['unknown_diff']:+.2f}p)")
    log(r["_per_band"].to_string())
    rows.append({"w_kl": w, "tag": tag, "path": path, "val_mse": best_mse,
                 "agree_all": r["agree_all"], "agree_outer": r["agree_outer"],
                 "unknown_diff": r["unknown_diff"]})

sweep = pd.DataFrame(rows).sort_values("agree_all", ascending=False)
sweep.to_csv(SWEEP_CSV, index=False, encoding="utf-8-sig")
log("\n" + "=" * 70)
log("sweep 요약 (1차 선별)")
log(sweep.drop(columns=["path"]).round(4).to_string(index=False))
log(f"\n저장: {SWEEP_CSV}")

best = sweep.iloc[0]
log(f"\n최고 후보: w_kl={best.w_kl} | 일치율 {best.agree_all:.2f}%")
log("\n주의: 이 1차 선별은 학습쌍과 같은 분포에서 잰 값이라 낙관적이다.")
log("      본 검증(UMAP 호출)에서 실제 판정을 확인해야 한다.")
log("\n다음 단계: run_decoder_v2_validate.py 로 본 검증 수행")
