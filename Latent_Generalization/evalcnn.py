#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CNN 평가 — 워크숍 플로우 05 단계를 세 데이터셋으로 일반화한다.

    MNIST/Fashion/CIFAR → [pixel | PCA | AE | UMAP] → Diffusion(DDIM)/Rectified Flow → Inverse → **CNN 평가**

평가 기준은 딱 두 가지다 (2026-09-17 결정).

  · **정확도** — 생성 이미지가 목표 클래스로 분류되는 비율. 전체 + 클래스별.
  · **unknown** — confidence 기준을 통과하지 못한 비율. 전체 + 클래스별.

FID·recall 은 여기서 재지 않는다. 그건 `Generate_Model/` 이 이미 하고 있고,
이 폴더는 워크숍 발표의 기준(CNN 정확도·unknown)을 그대로 이어받는 자리다.

unknown 임계값
--------------
**실제 테스트셋의 max-softmax 분포에서 하위 5% 지점**을 데이터셋마다 따로 잡는다.
고정값(0.9 등)을 쓰면 CIFAR 처럼 어려운 데이터셋은 실제 사진조차 절반이 unknown 이
되어 생성물과 비교가 안 된다. 분위수 기준이면 **정의상 실제 데이터의 unknown 율이
정확히 5%** 라, 생성물의 unknown 이 그보다 얼마나 높은지를 바로 읽을 수 있다.
`--q` 로 바꿀 수 있고, 참고용으로 0.9/0.5 고정 기준의 unknown 율도 같이 기록한다.

세 종류의 줄이 **같은 지표로** 들어간다. 이 셋을 나란히 놓지 않으면 숫자를 못 읽는다.

  kind=real   실제 테스트 이미지            ← 분류기 자체의 상한
  kind=recon  실제 이미지를 encode→decode   ← 그 잠재공간이 도달할 수 있는 상한
  kind=gen    생성 이미지                    ← 실제 측정 대상

출력: `results/cnn_<run>.csv` — 한 줄 = (run, kind, class). class="ALL" 이 전체.

    python evalcnn.py --ckpt ../Generate_Model/checkpoints/mnist_flow_seed0_s30000.pt
    python evalcnn.py --all                 # 체크포인트 전수
    python evalcnn.py --all --dataset mnist --n 10000
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.join(os.path.dirname(HERE), "Generate_Model")
sys.path.insert(0, GM)

from gm import classifier as C                              # noqa: E402
from gm import data as D                                    # noqa: E402
from gm import sampling as S                                # noqa: E402
from gm.utils import cuda_setup, load_ckpt                   # noqa: E402

sys.path.insert(0, GM)
from eval_baseline import rebuild                            # noqa: E402


# ── CNN 판정 ───────────────────────────────────────────────────────────────
@torch.no_grad()
def softmax_max(clf, X_uint8, device, bs=1000):
    """→ (pred [N], conf [N]) — argmax 클래스와 그 확률."""
    P, Cf = [], []
    for i in range(0, len(X_uint8), bs):
        p = F.softmax(clf(D.to_model(X_uint8[i:i + bs].to(device))).float(), dim=1)
        c, k = p.max(1)
        P.append(k.cpu()); Cf.append(c.cpu())
    return torch.cat(P), torch.cat(Cf)


def score(pred, conf, y, thr, n_class=10):
    """정확도·unknown 을 전체와 클래스별로. → DataFrame(class, n, acc, unknown, acc_known)

    · acc        목표 클래스로 분류된 비율. **unknown 도 분모에 포함**한다
                 (자신 없게 맞힌 것도 맞힌 것이고, 못 맞힌 것은 못 맞힌 것이다)
    · unknown    conf < thr 인 비율
    · acc_known  unknown 을 뺀 나머지 중의 정확도. 두 지표를 분리해 봐야
                 "틀린 것"과 "자신 없는 것"이 섞이지 않는다
    """
    ok, unk = (pred == y), (conf < thr)
    rows = []
    for c in list(range(n_class)) + ["ALL"]:
        m = torch.ones_like(y, dtype=torch.bool) if c == "ALL" else (y == c)
        n = int(m.sum())
        if n == 0:
            continue
        kn = m & ~unk
        rows.append(dict(cls=c, n=n,
                         acc=round(float(ok[m].float().mean()), 4),
                         unknown=round(float(unk[m].float().mean()), 4),
                         acc_known=round(float(ok[kn].float().mean()), 4) if int(kn.sum()) else np.nan))
    return pd.DataFrame(rows)


def thresholds(clf, ds, device, q):
    """실제 **테스트셋** max-softmax 분포에서 임계값을 잡는다.

    학습셋을 쓰면 분류기가 이미 본 이미지라 confidence 가 부풀려져 임계값이
    비현실적으로 높아진다. 테스트셋은 분류기도 생성물도 처음 보는 자료다."""
    Xte, Yte = D.load(ds, train=False)
    pred, conf = softmax_max(clf, torch.from_numpy(Xte), device)
    thr = float(np.quantile(conf.numpy(), q))
    return thr, torch.from_numpy(Xte), torch.from_numpy(Yte), pred, conf


def tag_of(cfg, step):
    return f"{cfg['name']}_s{step}"


def space_label(cfg):
    """`lat4x16kl`, `pca4x8` 같은 run 이름에서 사람이 읽을 공간 이름을 만든다."""
    sc = cfg.get("space_cfg") or {"space": "pixel"}
    k = sc["space"]
    if k == "pixel":
        return "pixel", "pixel", 1.0
    if k == "gpca":
        # 전역 PCA 는 조각내지 않으므로 (z_ch, z_hw) 가 없다. k 하나로 정해진다.
        return "gpca", f"전역PCA k={sc['k']}", sc["compression"]
    if k == "umap":
        # 디코더 학습쌍을 이름에 넣는다 — real 과 inverse 는 다른 실험이다
        pr = sc.get("pairs", "real")
        nm = f"UMAP k={sc['k']}" + ("" if pr == "real" else f" ({pr})")
        return "umap", nm, sc["compression"]
    zc, zh = sc["z_ch"], sc["z_hw"]
    dim = zc * zh * zh
    ch = D.SPEC[cfg["dataset"]]["ch"]
    comp = round(ch * 32 * 32 / dim, 2)
    name = ("AE" if k == "latent" else "PCA") + f" {zc}x{zh}x{zh}"
    if k == "latent" and cfg.get("kl"):
        name += "+KL"
    return k, name, comp


# ── 한 체크포인트 ──────────────────────────────────────────────────────────
def run_one(ckpt, a, dev, cache):
    ck = load_ckpt(ckpt, dev); cfg = ck["cfg"]; ds = cfg["dataset"]
    tag = tag_of(cfg, ck["step"])
    # ★ 조건을 바꿔 다시 잰 값은 **덮어쓰지 않는다** (README 규칙).
    #   기본 샘플러가 아니거나 guidance 를 켜면 파일명에 붙여 따로 남긴다.
    sfx = ""
    if a.sampler and a.sampler != S.DEFAULT_SAMPLER[cfg["method"]]:
        sfx += f"_{a.sampler}"
    # churn 은 **조건**이다. 접미사에 안 넣으면 0.613 과 0.760 이 같은 파일을 쓴다
    # (한쪽이 조용히 SKIP 되거나 덮어쓴다 — 2026-09-22 추가).
    if a.churn is not None and a.sampler == "euler_sde":
        sfx += f"_c{a.churn:g}"
    if a.guidance != 1.0:
        sfx += f"_w{a.guidance:g}"
    out = f"{HERE}/results/cnn_{tag}{sfx}.csv"
    if os.path.exists(out) and not a.force:
        print(f"[SKIP] {tag} — 이미 있음 (--force 로 덮어쓰기)"); return
    net, method, space = rebuild(cfg, dev)
    net.load_state_dict(ck["ema"]); net.eval()
    kind, sname, comp = space_label(cfg)
    print(f"\n[{tag}] {cfg['method']} · {sname} (압축 {comp}배) step={ck['step']} "
          f"학습 {ck['seconds']/3600:.2f}h", flush=True)

    if ds not in cache:
        clf, real_acc = C.get(ds, dev)
        thr, Xte, Yte, pred, conf = thresholds(clf, ds, dev, a.q)
        base = score(pred, conf, Yte, thr)
        cache[ds] = dict(clf=clf, real_acc=real_acc, thr=thr, Xte=Xte, Yte=Yte, base=base,
                         conf=conf)
        print(f"  분류기 테스트 정확도 {real_acc*100:.2f}%  · unknown 임계값 "
              f"{thr:.4f} (실제 하위 {a.q*100:.0f}%)", flush=True)
    cc = cache[ds]
    clf, thr = cc["clf"], cc["thr"]

    def pack(df, knd, extra):
        df = df.copy()
        df.insert(0, "run", tag); df.insert(1, "dataset", ds)
        df.insert(2, "space", sname); df.insert(3, "space_kind", kind)
        df.insert(4, "method", cfg["method"]); df.insert(5, "kind", knd)
        for k, v in extra.items():
            df[k] = v
        return df

    rows = [pack(cc["base"], "real",
                 dict(compression=comp, step=0, train_h=0.0, prep_sec=0.0,
                      sec_per_1000=np.nan, nfe=0, guidance=np.nan, thr=round(thr, 4)))]

    # 복원 기준선 — 실제 이미지를 그 공간으로 왕복시킨 것.
    # ★ 상한이 아니다 — 확률적 샘플러에서는 생성이 이 값을 넘는 조건이 있다.
    #   UMAP 은 2026-10-02 에 추가했다 (그전에는 이 행이 통째로 빠져 있었다).
    if kind in ("latent", "pca", "gpca", "umap"):
        Xt = cc["Xte"]; n = min(a.n, len(Xt))
        xr = []
        for i in range(0, n, 500):
            m = D.to_model(Xt[i:i + 500].to(dev))
            xr.append(D.to_image(space.decode(space.encode(m))).cpu())
        xr = torch.cat(xr)
        p, c = softmax_max(clf, xr, dev)
        rows.append(pack(score(p, c, cc["Yte"][:n], thr), "recon",
                         dict(compression=comp, step=0, train_h=0.0,
                              prep_sec=round(cfg.get("prep_seconds", 0.0), 1),
                              sec_per_1000=np.nan, nfe=0, guidance=np.nan,
                              thr=round(thr, 4))))
        r = rows[-1]; r0 = r[r.cls == "ALL"].iloc[0]
        print(f"  복원기준  정확도 {r0.acc*100:5.2f}%  unknown {r0.unknown*100:5.2f}%"
              f"  ← 진짜 이미지를 왕복시킨 값 (상한 아님)", flush=True)

    # 생성물
    sp = a.sampler or S.DEFAULT_SAMPLER[cfg["method"]]
    per = S.ORDER[sp] * (2 if a.guidance != 1.0 else 1)
    steps = max(1, round(a.nfe / per))
    # 샘플러 고유 인자. 여기서 안 넘기면 gm/flow.py 의 기본값(churn=0.5)으로 돌아가
    # "churn 을 지정했는데 결과가 같다" 는 엉터리 결론이 나온다 (2026-09-22).
    extra = {"churn": a.churn} if (a.churn is not None and sp == "euler_sde") else {}
    if extra:
        print(f"  샘플러 {sp} · churn={a.churn:g}", flush=True)
    x, y, st = S.generate(net, method, a.n, ds, w=a.guidance, steps=steps, sampler=sp,
                          seed=a.seed, batch=a.batch, device=dev, space=space, **extra)
    p, c = softmax_max(clf, x, dev)
    rows.append(pack(score(p, c, y, thr), "gen",
                     dict(compression=comp, step=ck["step"],
                          train_h=round(ck["seconds"] / 3600, 3),
                          prep_sec=round(cfg.get("prep_seconds", 0.0), 1),
                          sec_per_1000=st["sec_per_1000"], nfe=st["nfe"],
                          guidance=a.guidance, thr=round(thr, 4))))
    g = rows[-1]; g0 = g[g.cls == "ALL"].iloc[0]
    print(f"  생성물    정확도 {g0.acc*100:5.2f}%  unknown {g0.unknown*100:5.2f}%"
          f"  (NFE {st['nfe']}, {st['sec_per_1000']:.1f}s/1k)", flush=True)
    worst = g[g.cls != "ALL"].sort_values("acc").head(3)
    print("  최악 클래스: " + ", ".join(
        f"{D.CLASS_NAMES[ds][int(r.cls)]} {r.acc*100:.1f}%" for _, r in worst.iterrows()),
        flush=True)

    if a.save_grid:
        cs = f"_c{a.churn:g}" if extra else ""
        S.grid_png(x, f"{HERE}/figures/{tag}_{sp}{steps}{cs}_w{a.guidance:g}.png")

    tab = pd.concat(rows, ignore_index=True)
    # ★ 어느 샘플러로 잰 값인지 **파일 안에** 남긴다. 파일명에만 있으면 여러 CSV 를
    #   합칠 때 구분이 사라진다 — 실제로 common.py:load() 가 DDIM·DDPM·euler_sde 를
    #   같은 run 으로 겹쳐 읽고 있었다 (2026-09-23 발견, run 28개에 gen 줄 70개).
    tab["sampler"] = sp
    tab["churn"] = a.churn if extra else np.nan
    tab.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"  저장: {os.path.relpath(out, HERE)}", flush=True)


def main(a):
    dev = torch.device(a.device); cuda_setup()
    if a.all:
        cks = sorted(glob.glob(f"{GM}/checkpoints/*_s*.pt"))
        cks = [c for c in cks if "trainlog" not in c]
        if a.dataset:
            cks = [c for c in cks if os.path.basename(c).startswith(tuple(a.dataset))]
        # λ·스케일·KL 가중치 변종은 '표현공간 비교' 가 아니라 하이퍼파라미터 실험이다.
        # 기본 스윕에서 빼고, 필요하면 --ckpt 로 하나씩 부른다.
        if a.exclude:
            cks = [c for c in cks
                   if not any(e in os.path.basename(c) for e in a.exclude)]
        if a.latest_only:      # 같은 run 의 여러 step 중 마지막 것만
            best = {}
            for c in cks:
                b = os.path.basename(c)
                run, step = b.rsplit("_s", 1)
                best[run] = max(best.get(run, (0, None)),
                                (int(step.split(".")[0]), c))
            cks = [v[1] for v in sorted(best.values(), key=lambda t: t[1])]
    else:
        cks = [a.ckpt]
    print(f"평가 대상 {len(cks)}개\n" + "\n".join("  " + os.path.basename(c) for c in cks),
          flush=True)
    cache = {}
    for c in cks:
        try:
            run_one(c, a, dev, cache)
        except Exception as e:                      # 하나 실패해도 나머지는 계속
            print(f"[FAIL] {os.path.basename(c)} — {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt")
    p.add_argument("--all", action="store_true")
    p.add_argument("--dataset", nargs="*", help="mnist fashion cifar 중 골라서")
    p.add_argument("--exclude", nargs="*", default=["cg6k", "-sc_", "kl0.001"],
                   help="이름에 이게 들어가면 건너뛴다 (하이퍼파라미터 변종)")
    p.add_argument("--latest-only", action="store_true", default=True)
    p.add_argument("--n", type=int, default=10000, help="생성 표본수 (클래스당 n/10)")
    p.add_argument("--q", type=float, default=0.05, help="unknown 임계값 분위수")
    p.add_argument("--nfe", type=int, default=100, help="목표 함수평가 횟수")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--sampler")
    p.add_argument("--churn", type=float,
                   help="euler_sde 전용. 확산 eta=1 과 같은 노이즈 예산: "
                        "0.613(평균맞춤) · 0.760(중앙값맞춤). match_check.py 참조")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    p.add_argument("--save-grid", action="store_true", default=True)
    main(p.parse_args())
