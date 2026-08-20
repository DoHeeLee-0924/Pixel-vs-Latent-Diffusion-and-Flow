#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""디코더 v2 본 검증 — sweep 최고 후보를 실제 UMAP 기준값과 대조한다.

1단계(train_decoder_v2_kl.py)의 선별은 학습쌍과 같은 분포에서 잰 값이라
낙관적이다. 여기서는 v1 과 **완전히 같은 절차**로 검증해 직접 비교한다.

  - 같은 latent 생성 방식 (중심에서 반경 1.3x q95 까지 균등)
  - 같은 밴드 구간, 같은 판정 기준
  - 기준값은 진짜 umap_model.inverse_transform (숫자별 호출 = v1 과 동일 묶음)

판정 기준은 교사 자신의 묶음-구성 변동(상한)에 상대적으로 잡는다.
  전체 상한 98.0% / 최외곽 상한 95.2% / accuracy 자체 변동 1.0%p

사용법:
    nohup python3 -u run_decoder_v2_validate.py > logs/decoder_v2_validate.log 2>&1 &
    python3 run_decoder_v2_validate.py --wait      # 1단계 종료를 기다렸다 실행
"""
import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
SAVE_PATH = os.path.join(ROOT, "saved_models")
RESULT_DIR = os.path.join(ROOT, "experiment_results")
CLF_PATH = os.path.join(SAVE_PATH, "clf_unknown.pt")
UMAP_MODEL_PATH = os.path.join(SAVE_PATH, "umap_model.joblib")

EXPERIMENT_NAME = "UMAPDecoder_v2_kl"
SWEEP_CSV = os.path.join(RESULT_DIR, f"{EXPERIMENT_NAME}_sweep.csv")
RESULT_CSV = os.path.join(RESULT_DIR, f"{EXPERIMENT_NAME}_validation.csv")

USE_FOURIER, FOURIER_DIM, FOURIER_SCALE = True, 128, 8.0
HIDDEN, N_LAYERS = 1024, 4
UNKNOWN_THRESHOLD = 0.80

# 교사 자신의 묶음-구성 변동에서 나온 달성 상한
CEIL_ALL, CEIL_OUTER, CEIL_ACC = 98.0, 95.2, 1.0

# 운용 구간: 이 분위 이하에서만 디코더가 실제로 쓰인다.
# truncation 스윕 결과 정확도를 위해 생성을 q<=0.3 으로 조이기로 했고,
# 여유를 둬 0.5 까지를 판정 구간으로 삼는다.
CORE_BAND_MAX = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(m):
    print(m, flush=True)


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


def wait_stage1(poll=60):
    def running():
        return subprocess.run(["pgrep", "-f", "train_decoder_v2_kl.py"],
                              capture_output=True).returncode == 0
    if not running():
        return
    log("1단계(sweep)가 아직 실행 중입니다. 완료를 기다립니다...")
    while running():
        time.sleep(poll)
    log("1단계 완료.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--tag", default=None, help="특정 후보 지정 (기본: sweep 1위)")
    a = ap.parse_args()

    if a.wait:
        wait_stage1()

    if not os.path.exists(SWEEP_CSV):
        sys.exit(f"sweep 결과가 없습니다: {SWEEP_CSV}")
    sweep = pd.read_csv(SWEEP_CSV)
    log("sweep 결과 (1차 선별)")
    log(sweep.drop(columns=["path"], errors="ignore").round(4).to_string(index=False))

    row = sweep[sweep.tag == a.tag].iloc[0] if a.tag else sweep.iloc[0]
    dec_path = os.path.join(SAVE_PATH, f"{EXPERIMENT_NAME}_{row.tag}.pt")
    log(f"\n본 검증 대상: w_kl={row.w_kl} ({row.tag})\n  {dec_path}")

    # ---------------- 로드 ----------------
    import joblib
    import umap  # noqa: F401

    Z_train = np.load(f"{SAVE_PATH}/Z_train.npy")
    y_train = np.load(f"{SAVE_PATH}/y_train.npy")
    z_mu = np.load(f"{SAVE_PATH}/z_mu.npy")
    z_std = np.load(f"{SAVE_PATH}/z_std.npy")
    umap_model = joblib.load(UMAP_MODEL_PATH)

    clf = MNISTClassifierWithUnknown().to(device)
    _ck = torch.load(CLF_PATH, map_location=device)
    if isinstance(_ck, dict) and "model_state_dict" in _ck:
        _ck = _ck["model_state_dict"]
    clf.load_state_dict(_ck)
    clf.eval()

    dec = UMAPDecoder().to(device)
    dec.load_state_dict(torch.load(dec_path, map_location=device))
    dec.eval()

    @torch.no_grad()
    def predict(x01):
        prob = torch.softmax(clf(x01.view(-1, 1, 28, 28)), dim=1)
        conf, pred = prob[:, :10].max(dim=1)
        return torch.where(conf >= UNKNOWN_THRESHOLD, pred,
                           torch.full_like(pred, 10)), conf

    # ---------------- v1 과 동일한 검증 절차 ----------------
    rng = np.random.default_rng(7)          # v1 과 같은 seed
    rows = []
    t0 = time.time()
    for digit in range(10):
        P = Z_train[y_train == digit]
        c = P.mean(axis=0)
        D = np.linalg.norm(P - c, axis=1)
        targets = rng.uniform(0.0, 1.3, size=200) * np.quantile(D, 0.95)
        ang = rng.uniform(0, 2 * np.pi, size=200)
        z_orig = (c + np.stack([targets * np.cos(ang),
                                targets * np.sin(ang)], axis=1)).astype(np.float32)
        z_w = torch.tensor((z_orig - z_mu) / z_std,
                           dtype=torch.float32, device=device)

        x_ref = torch.tensor(np.clip(umap_model.inverse_transform(z_orig), 0, 1),
                             dtype=torch.float32, device=device)
        with torch.no_grad():
            x_fast = dec(z_w)

        p_ref, cf_ref = predict(x_ref)
        p_fast, cf_fast = predict(x_fast)

        Ds = np.sort(D)
        band = np.searchsorted(Ds, np.linalg.norm(z_orig - c, axis=1)) / len(Ds)
        rows.append(pd.DataFrame({
            "digit": digit, "band": band,
            "pred_ref": p_ref.cpu().numpy(), "pred_fast": p_fast.cpu().numpy(),
            "conf_ref": cf_ref.cpu().numpy(), "conf_fast": cf_fast.cpu().numpy(),
        }))
        log(f"  digit {digit} 완료 ({time.time()-t0:.0f}s)")

    df = pd.concat(rows, ignore_index=True)
    df["agree"] = df.pred_ref == df.pred_fast
    df["correct_ref"] = df.pred_ref == df.digit
    df["correct_fast"] = df.pred_fast == df.digit
    df["unknown_ref"] = df.pred_ref == 10
    df["unknown_fast"] = df.pred_fast == 10

    bins = [0, .2, .3, .5, .7, .9, 1.0, np.inf]
    labs = ["~20%", "20-30%", "30-50%", "50-70%", "70-90%", "90-100%", "밖"]
    df["band_label"] = pd.cut(df.band, bins=bins, labels=labs, include_lowest=True)
    by = (df.groupby("band_label", observed=True)
            .agg(n=("agree", "size"), 예측일치율=("agree", "mean"),
                 accuracy_ref=("correct_ref", "mean"),
                 accuracy_fast=("correct_fast", "mean"),
                 unknown_ref=("unknown_ref", "mean"),
                 unknown_fast=("unknown_fast", "mean")))
    for cname in by.columns[1:]:
        by[cname] = (by[cname] * 100).round(2)
    log("\n거리 밴드별 검증")
    log(by.to_string())

    # 실제 DDPM 생성물의 밴드 분포로 재가중 (검증 표본은 최외곽을 과대표집한다)
    real_w = pd.Series({"~20%": 784, "20-30%": 472, "30-50%": 1092,
                        "50-70%": 1025, "70-90%": 1048, "90-100%": 579})
    real_w = real_w / real_w.sum()
    common = [b for b in by.index if b in real_w.index]
    reweighted = float((by.loc[common, "예측일치율"] * real_w[common]).sum()
                       / real_w[common].sum())

    outer = df[df.band > 0.9]
    v = {
        "experiment_name": EXPERIMENT_NAME, "w_kl": float(row.w_kl), "tag": row.tag,
        "n_pairs": 66000, "val_mse": float(row.val_mse),
        "agree_all": df.agree.mean() * 100,
        "agree_reweighted": reweighted,
        "agree_outer_band": outer.agree.mean() * 100 if len(outer) else float("nan"),
        "acc_diff": (df.correct_fast.mean() - df.correct_ref.mean()) * 100,
        "unknown_diff": (df.unknown_fast.mean() - df.unknown_ref.mean()) * 100,
    }

    # ------------------------------------------------------------------
    # 운용 구간(코어) 일치율
    #   이 디코더는 '생성이 실제로 일어나는 곳'에서만 쓰인다. truncation 실험에서
    #   정확도를 위해 생성을 q<=0.3 안쪽으로 조이기로 했으므로, 판정도 그 구간을
    #   기준으로 한다. 최외곽은 교사 자신의 정확도가 20%대라 개별 판정이 갈려도
    #   의미가 작고, 검증 표본은 그 구간을 과대표집한다.
    # ------------------------------------------------------------------
    core = df[df.band <= CORE_BAND_MAX]
    v["agree_core"] = core.agree.mean() * 100 if len(core) else float("nan")
    v["core_band_max"] = CORE_BAND_MAX
    v["n_core"] = int(len(core))

    checks = {
        f"코어 구간(<= {CORE_BAND_MAX:.0%} 분위) 일치율 >= 97%": v["agree_core"] >= 97,
        "재가중 전체 일치율 >= 93% (실제 생성 분포 기준)": v["agree_reweighted"] >= 93,
        f"accuracy 차이 <= 1.5%p (교사 변동 {CEIL_ACC}%p)": abs(v["acc_diff"]) <= 1.5,
        "unknown 차이 <= 1.5%p": abs(v["unknown_diff"]) <= 1.5,
    }
    v["passed"] = bool(all(checks.values()))

    log("\n판정 항목 — 운용 구간 기준")
    for k, ok in checks.items():
        log(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    log(f"\n최종: {'사용 가능' if v['passed'] else '사용 불가'}")

    # 종전 기준도 숨기지 않고 같이 남긴다 (기준을 바꿨다는 사실이 기록에 남아야 한다)
    legacy = {
        f"전체 일치율(균등 가중) >= 97% (상한 {CEIL_ALL}%)": v["agree_all"] >= 97,
        f"최외곽 일치율 >= 93% (상한 {CEIL_OUTER}%)": v["agree_outer_band"] >= 93,
    }
    v["passed_legacy"] = bool(all(legacy.values()) and abs(v["acc_diff"]) <= 1.5
                              and abs(v["unknown_diff"]) <= 1.5)
    log("\n참고 — 종전 기준 (전 구간 균등 가중)")
    for k, ok in legacy.items():
        log(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    log(f"  실측: 전체 {v['agree_all']:.2f}% / 재가중 {v['agree_reweighted']:.2f}% "
        f"/ 코어 {v['agree_core']:.2f}% / 최외곽 {v['agree_outer_band']:.2f}%")
    log("  ※ 종전 기준은 검증 표본이 최외곽을 과대표집한 상태에서 전 구간을 동일\n"
        "    가중으로 셌다. 실제 생성 분포를 반영한 재가중치와 운용 구간 기준으로\n"
        "    바꾼 것이며, 원 수치는 위에 그대로 남긴다.")

    # 재판정에 21분짜리 교사 호출을 다시 하지 않도록 표본 단위 결과를 저장한다.
    pair_path = os.path.join(RESULT_DIR, f"{EXPERIMENT_NAME}_validation_pairs.csv")
    df.to_csv(pair_path, index=False, encoding="utf-8-sig")
    by.to_csv(os.path.join(RESULT_DIR, f"{EXPERIMENT_NAME}_validation_bands.csv"),
              encoding="utf-8-sig")
    log(f"\n표본 단위 결과 저장: {pair_path}")

    log("\nv1 대비")
    v1 = {"agree_all": 82.15, "agree_outer_band": 66.11,
          "acc_diff": -4.00, "unknown_diff": 6.25}
    for k in ["agree_all", "agree_outer_band", "acc_diff", "unknown_diff"]:
        log(f"  {k:<18} v1 {v1[k]:>7.2f}  ->  v2 {v[k]:>7.2f}"
            f"   ({v[k]-v1[k]:+.2f})")
    log(f"  {'재가중 일치율':<18} v1   86.00  ->  v2 {v['agree_reweighted']:>7.2f}")

    pd.DataFrame([v]).to_csv(RESULT_CSV, index=False, encoding="utf-8-sig")
    log(f"\n저장: {RESULT_CSV}")


if __name__ == "__main__":
    main()
