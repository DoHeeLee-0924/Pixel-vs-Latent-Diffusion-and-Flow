#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""③ CIFAR-10 시간-정확도 곡선 — 고친 하니스로 픽셀 baseline 을 먼저 세운다.

왜 다시 짜는가
--------------
`run_cifar_speed.py` 의 결과(100k step 내내 10%)는 예산 부족이 아니라 버그였다.
`run_cifar_diag.py` 로 분리해 잰 결과 (12k step, seed 0):

  · 모델은 정상 학습됨 — 1-step x0 복원이 t=100 에서 81.2%
  · 샘플러가 깨져 있었음 — abar[999]=2.4e-9 이라 x0=(x-...)/sqrt(abar) 가
    eps 오차를 2만배 증폭. 출력 std 67 → clamp(-1,1) 로 포화 → 무조건 10%
  · 잠재는 shape 까지 어긋나 있었음 — AE_HW=12 는 실제로 16x16 을 만드는데
    확산은 12x12 노이즈를 샘플링해 24x24 이미지를 디코드하고 있었음

고친 뒤 픽셀 88.8% / 잠재 50.0% (상한 93.0/92.7). 그래서 비교가 성립한다.

이 스크립트가 재는 것
---------------------
step 별 (누적 학습시간, 정확도, 생성시간) 곡선. 가이던스 w 는 자유 손잡이라
조건마다 최적이 다를 수 있으므로 **매 체크포인트에서 w 그리드를 다 재고 전부 남긴다**
(사후에 하나 고르는 게 아니라, 같은 w 로 공간끼리 비교할 수 있게).

공정성
------
  · 픽셀/잠재 같은 UNet 계열·스케줄·샘플러·분류기
  · --nd 로 깊이를 맞출 수 있다. 16x16 잠재는 기본 nd=1(3.2M), 픽셀은 nd=2(13.4M).
    잠재가 지면 "공간이 작아서" 인지 "모델이 1/4 이라서" 인지 갈라야 한다.
  · AE 는 1회성 인프라로 따로 계상

  python3 run_cifar_curve.py --which pixel
  python3 run_cifar_curve.py --which latent --ae-ch 8 --ae-hw 12
  python3 run_cifar_curve.py --which latent --ae-ch 8 --ae-hw 12 --nd 2   # 용량 맞춤
"""
import argparse, os, time
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import run_cifar_speed as C
from run_cifar_diag import ddpm, ddim
import cifar_diversity as DIV
import math

dev = C.dev; ABAR = C.ABAR; T_DIFF = C.T_DIFF
def log(m): print(m, flush=True)

TSTART = 934          # abar=0.0102. t=999 는 x0 오차를 2만배 증폭한다


class ResMLPBlock(nn.Module):
    def __init__(s, h, emb):
        super().__init__()
        s.n = nn.LayerNorm(h); s.f1 = nn.Linear(h, h); s.f2 = nn.Linear(h, h)
        s.e = nn.Linear(emb, h)
    def forward(s, z, e):
        h = s.f1(F.silu(s.n(z))) + s.e(F.silu(e))
        return z + s.f2(F.silu(h))


class ResMLP(nn.Module):
    """평평한 잠재용. 평범한 4층 MLP 가 실패해서 만들었다.

    왜 평범한 MLP 가 실패하는가(가설): eps 예측은 저노이즈 구간에서
    거의 항등사상을 요구하는데, skip 도 정규화도 없는 Linear+SiLU 스택은
    항등을 표현하기 어렵다. UNet 은 구조적으로 skip 을 갖고 있다.
    그래서 residual + LayerNorm 블록으로 바꾼다.
    """
    def __init__(s, k, emb=128, h=2048, depth=6):
        super().__init__(); s.emb = emb; s.nd = -1
        s.y = nn.Embedding(11, emb)
        s.t = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        s.inp = nn.Linear(k, h)
        s.blocks = nn.ModuleList([ResMLPBlock(h, emb) for _ in range(depth)])
        s.on = nn.LayerNorm(h); s.out = nn.Linear(h, k)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)   # 처음엔 항등에 가깝게
    def forward(s, z, t, y):
        e = s.t(C.sin_emb(t, s.emb) + s.y(y))
        h = s.inp(z)
        for b in s.blocks: h = b(h, e)
        return s.out(F.silu(s.on(h)))


class CondMLP(nn.Module):
    """평평한 잠재(PCA 등)용 확산모델. conv 를 쓸 공간구조가 없으므로 MLP 다.

    ★ 이게 구조 교란이다. AE-공간은 UNet, PCA 는 MLP 라 "잠재공간만 바꿨다"가
      갈래 사이에서는 성립하지 않는다. 갈래 안(PCA vs UMAP vs AE-flat)에서만 순수 비교다.
    """
    def __init__(s, k, emb=128, h=2048, depth=4):
        super().__init__(); s.emb = emb
        s.y = nn.Embedding(11, emb)
        s.t = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        layers = [nn.Linear(k + emb, h), nn.SiLU()]
        for _ in range(depth - 1): layers += [nn.Linear(h, h), nn.SiLU()]
        layers += [nn.Linear(h, k)]
        s.net = nn.Sequential(*layers)
        s.nd = 0
    def forward(s, z, t, y):
        return s.net(torch.cat([z, s.t(C.sin_emb(t, s.emb) + s.y(y))], 1))


# ─────────────────── center guidance (run_baseline_vs_umap 과 동일 정의)
def center_lambda_schedule(step, max_steps, final_lambda,
                           start_ratio=0.40, end_ratio=0.60,
                           final_ratio=0.90, warmup_base_ratio=0.20):
    p = step / max_steps
    base = final_lambda * warmup_base_ratio
    if p < start_ratio: return 0.0
    if p < end_ratio:
        u = (p - start_ratio) / (end_ratio - start_ratio)
        return base * (0.5 - 0.5 * math.cos(math.pi * u))
    if p < final_ratio: return base
    return final_lambda


def center_guidance_loss(z0_hat, y, centers_t, radii_t):
    """radius_norm 모드. z0_hat 은 [B, ...] 를 평탄화해서 쓴다."""
    d = torch.norm(z0_hat.flatten(1) - centers_t[y], dim=1)
    return ((d / radii_t[y].clamp_min(1e-6)) ** 2).mean()
SAMPLER_STEPS = 250   # DDPM ancestral. DDIM 100 보다 픽셀 +24%p


def _unet(shape, nd):
    m = C.CondUNet(shape[0], shape[1], nd=nd); m.y = nn.Embedding(11, 128)
    return m


def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    x, y = C.cifar()
    probe = C.Probe(x, y)
    real_acc = float((probe(torch.tensor(x[-2000:])) == y[-2000:]).mean() * 100)

    # 다양성용 실제 참조. 분류기 로지스틱은 x[:12000] 으로 학습했으므로 뒷부분에서 뽑는다.
    div_marks = sorted(int(v) for v in a.div_marks.split(",")) if a.div_marks else []
    real_f = {}
    if div_marks:
        pool = np.arange(len(x) - 20000, len(x))
        for c in range(10):
            idx = pool[y[pool] == c][:a.div_n]
            real_f[c] = probe.feats(torch.tensor(x[idx]))
        log(f"[DIV] 실제 참조 {a.div_n}장/클래스 × 10 준비 (표본수 매칭)")

    ae_sec = 0.0; lw = None
    if a.which == "latent":
        C.AE_LAT_CH, C.AE_LAT_HW = a.ae_ch, a.ae_hw
        ae, ae_sec, (mu, sd) = C.get_ae(x)
        with torch.no_grad():
            Z = torch.cat([ae.encode(torch.tensor(x[i:i+256]).to(dev)).cpu()
                           for i in range(0, len(x), 256)])
            Z = (Z - mu) / sd
            rec = ae.decode((Z[-2000:] * sd + mu).to(dev)).cpu()
        ceil = float((probe(rec) == y[-2000:]).mean() * 100)
        data = Z.numpy(); shape = tuple(Z.shape[1:])      # ★ 실측 shape
        if a.flat:
            # 대조군: 같은 잠재를 평탄화해 MLP 에 넣는다.
            # PCA-MLP 이 실패한 게 'PCA 잠재 탓' 인지 'MLP 탓' 인지 가른다.
            _sh = shape
            data = data.reshape(len(data), -1); shape = (data.shape[1],)
            _dec0 = None
        cv = round(float(np.quantile(np.abs(data), 0.9999)), 2)
        if a.flat:
            def decode(t_):
                z = t_.view(-1, *_sh)
                with torch.no_grad(): return ae.decode((z * sd + mu).to(dev)).cpu()
            tag = f"lat{_sh[0]}x{_sh[1]}flat"
        else:
            def decode(t_):
                with torch.no_grad(): return ae.decode((t_ * sd + mu).to(dev)).cpu()
            tag = f"lat{shape[0]}x{shape[1]}"
    elif a.which == "pca":
        from sklearn.decomposition import PCA
        t0 = time.time()
        flat = x.reshape(len(x), -1)
        pca = PCA(n_components=a.k, svd_solver="randomized", random_state=0).fit(flat)
        Zp = pca.transform(flat).astype(np.float32)
        ae_sec = time.time() - t0
        mu_p = Zp.mean(0)
        # ★ 정규화 방식이 결과를 가른다.
        #   percomp: 성분마다 std=1. N(0,I) 와는 맞지만 성분 0(std 7.44)과
        #            성분 1023(std 0.04)을 동등하게 만들어, 확산 손실이 1024차원에
        #            균등 배분된다. 상위 50개가 이미지의 84%인데도 그렇다.
        #   global : 전체 std 하나로만 나눈다. 분산 구조가 보존돼 손실이 자연히
        #            큰 성분에 쏠린다. Stable Diffusion 의 단일 scale factor 방식.
        #   varw   : percomp 로 정규화하되 손실을 설명분산으로 가중한다.
        if a.pca_norm == "percomp":
            sd_p = Zp.std(0); lw = None
        elif a.pca_norm == "global":
            sd_p = np.full(a.k, float(Zp.std()), dtype=np.float32); lw = None
        else:  # varw
            sd_p = Zp.std(0)
            v = pca.explained_variance_ / pca.explained_variance_.sum()
            lw = torch.tensor((v / v.mean()).astype(np.float32), device=dev)
        Zn = (Zp - mu_p) / sd_p
        def decode(s):
            z = s.numpy() * sd_p + mu_p
            r = np.clip(pca.inverse_transform(z), 0, 1).reshape(-1, 3, 32, 32)
            return torch.tensor(r.astype(np.float32))
        log(f"[pca] 정규화={a.pca_norm} | 정규화후 성분별 std "
            f"{[round(float(Zn[:,i].std()),2) for i in (0,50,1023)]}")
        ceil = float((probe(decode(torch.tensor(Zn[-2000:]))) == y[-2000:]).mean() * 100)
        data = Zn; shape = (a.k,)
        cv = round(float(np.quantile(np.abs(data), 0.9999)), 2)
        tag = f"pca{a.k}{'' if a.pca_norm == 'percomp' else '_' + a.pca_norm}"
    else:
        ceil = real_acc
        data = (x * 2 - 1); shape = (3, 32, 32); cv = 1.0
        def decode(s): return (s.clamp(-1, 1) + 1) / 2
        tag = "pixel"

    nd = a.nd if a.nd > 0 else None
    flatmode = a.which == "pca" or a.flat
    if flatmode:
        mk = (lambda: ResMLP(shape[0])) if a.mlp == "res" else (lambda: CondMLP(shape[0]))
    else:
        mk = lambda: _unet(shape, nd)
    model = mk().to(dev)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=1e-4)
    ema = C.EMA(model, decay=0.9995)
    dl = DataLoader(TensorDataset(torch.tensor(data), torch.tensor(y, dtype=torch.long)),
                    batch_size=C.BATCH, shuffle=True, drop_last=True)
    log(f"[{tag}] shape {shape} | nd {model.nd} | {nparam:.2f}M | 천장 {ceil:.1f}%"
        f" | clamp ±{cv} | AE 1회성 {ae_sec:.0f}s")

    centers_t = radii_t = None
    if a.lam > 0:
        # 클래스 중심과 90% 분위 반경. 평탄화한 잠재(또는 픽셀) 좌표에서 잡는다.
        flat = data.reshape(len(data), -1)
        cs, rs = [], []
        for c in range(10):
            pts = flat[y == c]; m0 = pts.mean(0)
            cs.append(m0); rs.append(float(np.quantile(np.linalg.norm(pts - m0, axis=1), 0.90)))
        centers_t = torch.tensor(np.stack(cs), dtype=torch.float32, device=dev)
        radii_t = torch.tensor(np.array(rs), dtype=torch.float32, device=dev)
        log(f"[center] λ={a.lam:g} ON — radius_norm | 반경 중앙값 {np.median(rs):.1f}"
            f" | 차원 {flat.shape[1]}")

    marks = sorted(int(v) for v in a.marks.split(","))
    ws = [float(v) for v in a.ws.split(",")]
    n = a.eval_n
    yy = torch.arange(10, device=dev).repeat_interleave(n); ytrue = yy.cpu().numpy()
    lamtag = "" if a.lam <= 0 else f"_lam{a.lam:g}"
    lamtag += "" if a.mlp == "plain" else "_resmlp"
    out = a.out or f"{C.RESULT}/cifar_curve_{tag}_nd{model.nd}{lamtag}_seed{a.seed}.csv"

    dout = out.replace("cifar_curve_", "cifar_div_")
    if dout == out: dout = out.replace(".csv", "_div.csv")   # 사용자 지정 --out 대비
    rows = []; drows = []; it = iter(dl); step = 0; t_train = 0.0
    while step < marks[-1]:
        try: xb, yb = next(it)
        except StopIteration: it = iter(dl); xb, yb = next(it)
        xb, yb = xb.to(dev), yb.to(dev)
        torch.cuda.synchronize(); t0 = time.time()
        yb = torch.where(torch.rand_like(yb, dtype=torch.float) < a.drop,
                         torch.full_like(yb, 10), yb)          # CFG 용 라벨 dropout
        ti = torch.randint(0, T_DIFF, (xb.size(0),), device=dev)
        eps = torch.randn_like(xb); ab = ABAR[ti].view(-1, *([1] * (xb.dim() - 1)))
        xt = torch.sqrt(ab) * xb + torch.sqrt(1 - ab) * eps
        eps_hat = model(xt, ti.float() / (T_DIFF - 1), yb)
        loss = (F.mse_loss(eps_hat, eps) if lw is None
                else ((eps_hat - eps) ** 2 * lw).mean())
        if centers_t is not None:
            lm = center_lambda_schedule(step + 1, marks[-1], a.lam)
            if lm > 0:
                z0h = (xt - torch.sqrt(1 - ab) * eps_hat) / torch.sqrt(ab)
                # ★ 원본(MNIST)은 T=100 이라 z0_hat 이 안정적이지만 여기는 T=1000 이라
                #   abar[999]=2.4e-9 에서 z0_hat 이 1e4 까지 튄다. center loss 가 1e8 이 되어
                #   clip 을 걸어도 방향이 노이즈가 된다. 샘플러에 쓴 것과 같은 clamp 를 건다.
                z0h = z0h.clamp(-cv, cv)
                # 라벨 dropout 으로 null(10) 이 된 표본은 클래스 중심이 없으므로 제외
                keep = yb < 10
                if keep.any():
                    loss = loss + lm * center_guidance_loss(z0h[keep], yb[keep], centers_t, radii_t)
        opt.zero_grad(set_to_none=True); loss.backward()
        if centers_t is not None:
            # center loss 는 값이 수백 단위라 클리핑 없이는 gradient 가 모델을 부순다
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step(); ema.update(model)
        torch.cuda.synchronize(); t_train += time.time() - t0
        step += 1
        if step in marks:
            em = mk().to(dev); ema.copy_to(em); em.eval()
            for w in ws:
                torch.cuda.synchronize(); g0 = time.time(); outs = []
                for i in range(0, len(yy), 250):
                    outs.append(ddpm(em, yy[i:i+250], shape, steps=SAMPLER_STEPS,
                                     clamp=True, w=w, cv=cv, tstart=TSTART).cpu())
                img = decode(torch.cat(outs))
                torch.cuda.synchronize(); gs = time.time() - g0
                acc = float((probe(img) == ytrue).mean() * 100)
                rows.append(dict(space=tag, nd=model.nd, param_M=round(nparam, 2), seed=a.seed,
                                 lam=a.lam, step=step, cfg_w=w, train_sec=round(t_train, 1), accuracy=acc,
                                 real_acc=real_acc, ceiling=round(ceil, 2),
                                 gen_sec_per1000=round(gs / len(yy) * 1000, 2),
                                 onetime_sec=round(ae_sec, 1)))
                log(f"  step {step:6d} w={w:<4} | acc {acc:5.1f}%  학습 {t_train:6.0f}s"
                    f"  생성 {rows[-1]['gen_sec_per1000']:6.2f}s/1000")
            pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")

            if step in div_marks:
                yd = torch.arange(10, device=dev).repeat_interleave(a.div_n)
                for w in ws:
                    torch.cuda.synchronize(); g0 = time.time(); outs = []
                    for i in range(0, len(yd), 250):
                        outs.append(ddpm(em, yd[i:i+250], shape, steps=SAMPLER_STEPS,
                                         clamp=True, w=w, cv=cv, tstart=TSTART).cpu())
                    img = decode(torch.cat(outs))
                    torch.cuda.synchronize(); gs = time.time() - g0
                    gf = probe.feats(img)                       # ViT 통과 1회로 정확도+다양성
                    pred = probe.lr.predict(gf)
                    acc = float((pred == yd.cpu().numpy()).mean() * 100)
                    per = [DIV.evaluate(real_f[c], gf[c*a.div_n:(c+1)*a.div_n]) for c in range(10)]
                    m = {k2: float(np.mean([q[k2] for q in per])) for k2 in per[0]}
                    drows.append(dict(space=tag, nd=model.nd, param_M=round(nparam, 2), seed=a.seed,
                                      lam=a.lam, step=step, cfg_w=w, n_per_class=a.div_n,
                                      train_sec=round(t_train, 1), accuracy=acc,
                                      real_acc=real_acc, ceiling=round(ceil, 2),
                                      gen_sec_per1000=round(gs / len(yd) * 1000, 2),
                                      onetime_sec=round(ae_sec, 1),
                                      **{k2: round(v, 4) for k2, v in m.items()}))
                    log(f"  [DIV] step {step} w={w:<4} | acc {acc:5.1f}%  coverage {m['coverage']:.3f}"
                        f"  recall {m['recall']:.3f}  density {m['density']:.3f}  퍼짐 {m['spread']:.3f}")
                pd.DataFrame(drows).to_csv(dout, index=False, encoding="utf-8-sig")
                torch.save(ema.sh, f"{C.SAVE}/cifar_curve_{tag}_nd{model.nd}_s{step}_seed{a.seed}.pt")

            del em; torch.cuda.empty_cache(); model.train()
    log(f"저장: {out}" + (f" / {dout}" if drows else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["pixel", "latent", "pca"], required=True)
    ap.add_argument("--k", type=int, default=1024, help="pca 성분 수")
    ap.add_argument("--pca-norm", choices=["percomp", "global", "varw"], default="percomp")
    ap.add_argument("--mlp", choices=["plain", "res"], default="plain")
    ap.add_argument("--flat", action="store_true", help="공간 AE 잠재를 평탄화해 MLP 로 (대조군)")
    ap.add_argument("--ae-ch", type=int, default=8)
    ap.add_argument("--ae-hw", type=int, default=12)
    ap.add_argument("--nd", type=int, default=0, help="0=자동")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--marks", default="2000,5000,10000,20000,40000")
    ap.add_argument("--ws", default="1,3,5,7")
    ap.add_argument("--eval-n", type=int, default=50)
    ap.add_argument("--lam", type=float, default=0.0, help="center guidance 최종 λ (0=끔)")
    ap.add_argument("--div-marks", default="20000,40000", help="다양성까지 재는 step")
    ap.add_argument("--div-n", type=int, default=200, help="다양성용 클래스당 표본(real 과 동수)")
    ap.add_argument("--out", default="")
    main(ap.parse_args())
