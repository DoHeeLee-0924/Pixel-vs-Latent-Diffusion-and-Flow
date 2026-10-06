#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Time-to-accuracy 평가 — "목표 정확도까지 **학습 시간**이 얼마나 걸리나".

설계 (2026-09-17 결정)
----------------------
· 목표 정확도 = **실제 테스트셋 분류 정확도 × 0.95** (데이터셋마다 하나, 모든 공간에 동일)
    MNIST 99.69 → 94.71 · Fashion 95.13 → 90.37 · CIFAR 94.07 → 89.37
· 학습은 시간 기준으로 돌고 체크포인트를 일정 간격(MNIST·Fashion 2분, CIFAR 10분)으로 남긴다
  (`train_baseline.py --max-minutes --ckpt-every-min`, 체크포인트는 `checkpoints/tta/`)
· **기준 시간** = 픽셀 Diffusion 과 Flow 가 **둘 다** 목표에 도달한 시점 (둘 중 늦은 것)
· 잠재 공간은 기준 시간까지 학습한다 (도달해도 멈추지 않는다)
· 평가마다 생성 시간(초/1000장, 디코딩 포함)도 잰다

도달 판정 — 잡음 때문에 두 단계로 한다
---------------------------------------
1. **scan**  n=2000 으로 시간 순서대로 평가. 목표를 3번 연속 넘으면 거기서 멈춘다
   (`--full` 이면 전부). n=2000 의 표준오차는 90% 부근 ±0.7%p 라 이것만으로 판정하지 않는다
2. **confirm**  scan 이 처음 (목표 − 1%p) 를 넘은 곳 바로 앞부터 n=10000 으로 다시 재서
   **n=10000 에서 2번 연속 목표 이상인 첫 체크포인트**를 도달 시점으로 한다.
   마지막 체크포인트(= 상한 시간)도 항상 n=10000 으로 잰다 → '같은 시간의 최종 정확도'

출력
----
results/tta/<run>.csv    한 줄 = (ckpt, n, kind, cls). kind=gen|recon, cls="ALL" 이 전체
results/tta/summary.csv  run 마다 도달 여부·도달 시간·최종 정확도·생성 시간·기준 시간

    python eval_tta.py --run mnist_diffusion_seed0_tta            # scan + confirm
    python eval_tta.py --run cifar_flow-lat4x16kl_seed0_tta --full
    python eval_tta.py --summary                                  # 요약 + 기준시간
    python eval_tta.py --tref mnist                               # 기준시간(분)만 출력
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.join(os.path.dirname(HERE), "Generate_Model")
sys.path.insert(0, GM)
sys.path.insert(0, HERE)

from gm import classifier as C                              # noqa: E402
from gm import data as D                                    # noqa: E402
from gm import sampling as S                                # noqa: E402
from gm.utils import cuda_setup, load_ckpt                   # noqa: E402
from eval_baseline import rebuild                            # noqa: E402
from evalcnn import score, softmax_max, space_label, thresholds   # noqa: E402

CKDIR = f"{GM}/checkpoints/tta"
OUT = f"{HERE}/results/tta"
TARGET_FRAC = 0.95
SCAN_N, CONFIRM_N = 2000, 10000
SCAN_SLACK = 0.01          # scan 에서 이만큼 모자라도 confirm 후보로 본다
SCAN_STOP = 3              # scan 이 목표를 이만큼 연속 넘으면 scan 종료
CONFIRM_RUN = 2            # n=10000 에서 이만큼 연속 넘어야 도달


def ckpts_of(run):
    """→ [(tag, path)] 시간순. 파일명 `<run>_m0012.pt`."""
    fs = glob.glob(f"{CKDIR}/{run}_m*.pt")
    tag = lambda f: re.search(r"_(m\d+)\.pt$", f).group(1)
    return sorted(((tag(f), f) for f in fs), key=lambda t: int(t[0][1:]))


def real_acc(ds):
    d = torch.load(f"{GM}/checkpoints/clf_{ds}.pt", map_location="cpu", weights_only=False)
    return float(d["test_acc"])


def target_of(ds):
    return real_acc(ds) * TARGET_FRAC


class Evaluator:
    """run 하나. 네트워크·공간·분류기는 한 번만 올리고 체크포인트마다 가중치만 바꾼다."""

    def __init__(self, run, a, dev):
        self.run, self.a, self.dev = run, a, dev
        self.cks = ckpts_of(run)
        if not self.cks:
            raise SystemExit(f"[없음] {CKDIR}/{run}_m*.pt")
        ck = load_ckpt(self.cks[0][1], dev)
        self.cfg = cfg = ck["cfg"]
        self.ds = cfg["dataset"]
        self.net, self.method, self.space = rebuild(cfg, dev)
        self.kind, self.sname, self.comp = space_label(cfg)
        self.clf, self.real_acc = C.get(self.ds, dev)
        self.thr, self.Xte, self.Yte, _, _ = thresholds(self.clf, self.ds, dev, a.q)
        self.target = self.real_acc * TARGET_FRAC
        self.path = f"{OUT}/{run}.csv"
        self.df = (pd.read_csv(self.path, encoding="utf-8-sig", dtype={"cls": str})
                   if os.path.exists(self.path) else pd.DataFrame())
        self.warm = False
        # --protocol: 보고서와 같은 확률적 샘플러 (확산 ddpm · 흐름 euler_sde churn 0.760).
        # 없으면 예전 기본값(ddim/euler, 결정적) — 2026-09-17 results/tta 가 이쪽이다
        if a.protocol:
            sp = "ddpm" if cfg["method"] == "diffusion" else "euler_sde"
        else:
            sp = S.DEFAULT_SAMPLER[cfg["method"]]
        self.extra = {"churn": a.churn} if sp == "euler_sde" else {}
        self.sampler, self.steps = sp, max(1, round(a.nfe / S.ORDER[sp]))
        print(f"\n[{run}] {cfg['method']} · {self.sname} · 체크포인트 {len(self.cks)}개 "
              f"({self.cks[0][0]}~{self.cks[-1][0]})\n  목표 {self.target*100:.2f}% "
              f"(실제 {self.real_acc*100:.2f}% × {TARGET_FRAC})  unknown 임계 {self.thr:.4f}"
              f"  샘플러 {sp}{' churn=%g' % a.churn if self.extra else ''}",
              flush=True)

    # ── 저장된 값 조회 ──
    def acc(self, tag, n):
        if self.df.empty:
            return None
        m = ((self.df.ckpt == tag) & (self.df.n == n) & (self.df.kind == "gen")
             & (self.df.cls == "ALL"))
        return float(self.df[m].acc.iloc[0]) if m.any() else None

    def _append(self, rows):
        self.df = pd.concat([self.df, rows], ignore_index=True)
        os.makedirs(OUT, exist_ok=True)
        self.df.to_csv(self.path, index=False, encoding="utf-8-sig")

    def _base(self, df, kind, extra):
        df = df.copy()
        df["cls"] = df["cls"].astype(str)
        head = dict(run=self.run, dataset=self.ds, space=self.sname, space_kind=self.kind,
                    method=self.cfg["method"], kind=kind)
        for i, (k, v) in enumerate(head.items()):
            df.insert(i, k, v)
        for k, v in extra.items():
            df[k] = v
        return df

    # ── 복원 천장 (run 당 한 번) ──
    def recon(self):
        if self.kind not in ("latent", "pca"):
            return
        if not self.df.empty and (self.df.kind == "recon").any():
            return
        xr = []
        with torch.no_grad():
            for i in range(0, len(self.Xte), 500):
                m = D.to_model(self.Xte[i:i + 500].to(self.dev))
                xr.append(D.to_image(self.space.decode(self.space.encode(m))).cpu())
        p, c = softmax_max(self.clf, torch.cat(xr), self.dev)
        r = self._base(score(p, c, self.Yte, self.thr), "recon",
                       self._extra("-", len(self.Xte), step=0, sec=0.0, gen=np.nan))
        self._append(r)
        a0 = r[r.cls == "ALL"].acc.iloc[0]
        print(f"  복원천장 {a0*100:.2f}%", flush=True)

    def _extra(self, tag, n, step, sec, gen):
        return dict(ckpt=tag, minute=(int(tag[1:]) if tag != "-" else np.nan), n=n,
                    step=step, train_sec=round(sec, 1), train_min=round(sec / 60, 2),
                    sec_per_1000=gen, nfe=self.a.nfe, sampler=self.sampler,
                    churn=self.extra.get("churn", np.nan), compression=self.comp,
                    thr=round(self.thr, 4), real_acc=round(self.real_acc, 4),
                    target=round(self.target, 4),
                    prep_sec=round(self.cfg.get("prep_seconds", 0.0), 1),
                    startup_sec=self.cfg.get("startup_seconds", np.nan))

    # ── 체크포인트 하나 평가 ──
    def gen(self, i, n):
        tag, path = self.cks[i]
        got = self.acc(tag, n)
        if got is not None:
            return got
        ck = load_ckpt(path, self.dev)
        self.net.load_state_dict(ck["ema"]); self.net.eval()
        if not self.warm:
            # 첫 생성은 cuDNN autotune 이 섞여 느리다 → 한 번 버리고 잰다
            S.generate(self.net, self.method, self.a.batch, self.ds, steps=self.steps,
                       sampler=self.sampler, seed=123, batch=self.a.batch, device=self.dev,
                       space=self.space, **self.extra)
            self.warm = True
        x, y, st = S.generate(self.net, self.method, n, self.ds, w=1.0, steps=self.steps,
                              sampler=self.sampler, seed=self.a.seed, batch=self.a.batch,
                              device=self.dev, space=self.space, **self.extra)
        p, c = softmax_max(self.clf, x, self.dev)
        r = self._base(score(p, c, y, self.thr), "gen",
                       self._extra(tag, n, ck["step"], ck["seconds"], st["sec_per_1000"]))
        self._append(r)
        a0 = float(r[r.cls == "ALL"].acc.iloc[0]); u0 = float(r[r.cls == "ALL"].unknown.iloc[0])
        mark = "✓" if a0 >= self.target else " "
        print(f"  {tag} {ck['seconds']/60:6.1f}분 step {ck['step']:>7d}  n={n:<5d} "
              f"정확도 {a0*100:5.2f}% {mark} unknown {u0*100:5.2f}%  "
              f"생성 {st['sec_per_1000']:.1f}s/1k", flush=True)
        if n == CONFIRM_N and self.a.save_grid:
            S.grid_png(x, f"{HERE}/figures/{os.path.basename(OUT)}/{self.run}_{tag}.png")
        return a0

    # ── scan → confirm ──
    def scan(self):
        T, k, first = self.target, 0, None
        for i in range(len(self.cks)):
            acc = self.gen(i, SCAN_N)
            if first is None and acc >= T - SCAN_SLACK:
                first = i
            k = k + 1 if acc >= T else 0
            if k >= SCAN_STOP and not self.a.full:
                print(f"  scan: {SCAN_STOP}회 연속 도달 → scan 종료", flush=True)
                break
        return first

    def confirm(self, first):
        T, last = self.target, len(self.cks) - 1
        self.gen(last, CONFIRM_N)                 # 상한 시간의 최종 정확도는 항상
        if first is None:
            print("  confirm: scan 에서 후보 없음 → 미도달", flush=True)
            return None
        j = max(0, first - 1)
        while j > 0 and self.gen(j, CONFIRM_N) >= T:   # '처음' 인지 뒤로 확인
            j -= 1
        for i in range(j, last + 1):
            if self.gen(i, CONFIRM_N) < T:
                continue
            ok = all(self.gen(i + d, CONFIRM_N) >= T
                     for d in range(1, CONFIRM_RUN) if i + d <= last)
            if ok:
                tag = self.cks[i][0]
                print(f"  ★ 도달: {tag}", flush=True)
                return i
        print("  confirm: n=10000 에서 연속 도달 없음 → 미도달", flush=True)
        return None


# ── 요약 ──────────────────────────────────────────────────────────────────
def crossing(g, target):
    """n=10000 행들(시간순)에서 CONFIRM_RUN 연속 ≥ target 인 첫 행. 없으면 None."""
    g = g.sort_values("train_sec").reset_index(drop=True)
    for i in range(len(g)):
        seg = g.iloc[i:i + CONFIRM_RUN]
        # 연속성: 체크포인트 순번이 이어져야 한다 (중간이 평가 안 됐으면 인정하지 않음)
        if len(seg) and (seg.acc >= target).all():
            mins = seg.minute.astype(int).tolist()
            if len(seg) == CONFIRM_RUN and not _adjacent(g.run.iloc[0], mins):
                continue
            return g.iloc[i]
    return None


def _adjacent(run, mins):
    tags = [int(t[1:]) for t, _ in ckpts_of(run)]
    if not tags:                 # 체크포인트를 지운 뒤라면 연속성은 confirm 단계가 이미 보장했다
        return True
    idx = [tags.index(m) for m in mins if m in tags]
    return len(idx) == len(mins) and all(b - a == 1 for a, b in zip(idx, idx[1:]))


def summary(verbose=True):
    fs = sorted(glob.glob(f"{OUT}/*.csv"))
    fs = [f for f in fs if os.path.basename(f) not in ("summary.csv",)]
    rows = []
    for f in fs:
        df = pd.read_csv(f, encoding="utf-8-sig", dtype={"cls": str})
        g = df[(df.kind == "gen") & (df.cls == "ALL")]
        if g.empty:
            continue
        run, ds = g.run.iloc[0], g.dataset.iloc[0]
        T = float(g.target.iloc[0])
        big = g[g.n == CONFIRM_N]
        hit = crossing(big, T) if len(big) else None
        last_tag = ckpts_of(run)[-1][0] if ckpts_of(run) else None
        fin = big[big.ckpt == last_tag]
        rc = df[(df.kind == "recon") & (df.cls == "ALL")]
        rows.append(dict(
            dataset=ds, run=run, space=g.space.iloc[0], space_kind=g.space_kind.iloc[0],
            method=g.method.iloc[0], target=T,
            reached=hit is not None,
            reach_min=(float(hit.train_min) if hit is not None else np.nan),
            reach_step=(int(hit.step) if hit is not None else np.nan),
            reach_acc=(float(hit.acc) if hit is not None else np.nan),
            max_min=(float(fin.train_min.iloc[0]) if len(fin) else np.nan),
            final_acc=(float(fin.acc.iloc[0]) if len(fin) else np.nan),
            final_unknown=(float(fin.unknown.iloc[0]) if len(fin) else np.nan),
            recon_acc=(float(rc.acc.iloc[0]) if len(rc) else np.nan),
            gen_sec_per_1000=float(g.sec_per_1000.median()),
            prep_sec=float(g.prep_sec.iloc[0]), startup_sec=float(g.startup_sec.iloc[0]),
            n_ckpt_evaluated=int(g.ckpt.nunique())))
    s = pd.DataFrame(rows)
    if s.empty:
        print("결과 없음"); return s
    tref = {ds: tref_of(s, ds) for ds in s.dataset.unique()}
    s["tref_min"] = s.dataset.map(lambda d: tref[d][0])
    s["tref_note"] = s.dataset.map(lambda d: tref[d][1])
    s.to_csv(f"{OUT}/summary.csv", index=False, encoding="utf-8-sig")
    if verbose:
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(s[["dataset", "run", "target", "reached", "reach_min", "final_acc",
                     "max_min", "recon_acc", "gen_sec_per_1000", "tref_min"]].to_string())
    return s


def tref_of(s, ds):
    """픽셀 Diffusion·Flow 둘 다 도달한 시점(둘 중 늦은 것). 하나라도 미도달이면
    픽셀 상한 시간을 기준으로 쓰고 note 에 적는다."""
    p = s[(s.dataset == ds) & (s.space_kind == "pixel")]
    if set(p.method) != {"diffusion", "flow"}:
        return np.nan, "픽셀 두 방법 결과가 아직 없음"
    if p.reached.all():
        return float(p.reach_min.max()), "둘 다 도달"
    return float(p.max_min.max()), "픽셀 미도달 → 상한 시간 사용"


def main(a):
    global CKDIR, OUT
    CKDIR, OUT = a.ckdir or CKDIR, a.out or OUT
    if a.summary or a.tref:
        s = summary(verbose=not a.tref)
        if a.tref:
            t, note = tref_of(s, a.tref)
            if math.isnan(t):
                print(f"[없음] {a.tref}: {note}", file=sys.stderr); sys.exit(1)
            print(f"{t:.2f}")
            print(f"[{a.tref}] 기준시간 {t:.2f}분 ({note})", file=sys.stderr)
        return
    dev = torch.device(a.device); cuda_setup()
    for run in a.run:
        ev = Evaluator(run, a, dev)
        ev.recon()
        first = ev.scan()
        ev.confirm(first)
    summary()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="*", default=[])
    p.add_argument("--full", action="store_true", help="scan 을 조기종료하지 않는다")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--tref", help="데이터셋의 기준시간(분)을 stdout 에")
    p.add_argument("--nfe", type=int, default=100)
    p.add_argument("--ckdir", help="기본 Generate_Model/checkpoints/tta")
    p.add_argument("--out", help="기본 results/tta")
    p.add_argument("--protocol", action="store_true",
                   help="보고서 샘플러(ddpm / euler_sde). 결과는 --out 으로 따로 둘 것")
    p.add_argument("--churn", type=float, default=0.760)
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-grid", action="store_true", default=True)
    main(p.parse_args())
