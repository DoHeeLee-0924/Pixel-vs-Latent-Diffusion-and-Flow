#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""단계 1 — 디코더 병목 측정. 이 프로젝트의 생사를 가르는 실험.

지금까지 잰 것은 전부 **잠재 기하**였다 (purity, silhouette, dom_weight).
그런데 파이프라인은 이것이다:

    z ∈ R^k  ──디코더──>  이미지

MNIST 는 내용이 사실상 2차원(숫자 정체성 + 약간의 스타일)이라 k=2 로 겨우 된다
(그래서도 unknown_rate 가 10~17% 였다). CIFAR 는 숫자 2개로 32x32x3 을 만들어야 한다.
개 한 마리의 품종·자세·배경·조명이 전부 2개 숫자에 들어가야 한다.

★ 함정
    저차원 디코더는 클래스 평균 같은 흐릿한 프로토타입을 뱉는데,
    **분류기는 그걸 정확히 맞춘다.** 정확도 95% 가 나오면서 생성물은 쓸모없는 상태.
    그래서 정확도를 지표로 쓰면 안 된다. 붕괴를 직접 재는 지표가 필요하다:

        var_ratio = 복원 이미지의 클래스내 분산 / 실제 이미지의 클래스내 분산
                    1 에 가까워야 정상. 0 에 가까우면 프로토타입 붕괴.

두 곡선이 교차하는 구간이 이 방법이 작동할 수 있는 유일한 창이다
    복원 품질  (차원↑ 좋아짐)
    purity     (차원↑ 나빠짐 — 고차원에서 거리 집중으로 반경 개념이 흐려진다)
창이 없으면 UMAP-잠재 접근은 MNIST 전용이라는 것이 확정된다.

  python3 run_decoder_dim_sweep.py
  DIMS=2,8 DATASETS=cifar10 python3 run_decoder_dim_sweep.py
"""
import os, time, math, json
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
import umap
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms

ROOT   = "/home/ldh3122/SCLAB_2026FW"
DATA   = f"{ROOT}/data"
RESULT = f"{ROOT}/experiment_results"
REPORT = f"{ROOT}/report_outputs"
CACHE  = f"{ROOT}/eval_cache/dim_sweep"
os.makedirs(CACHE, exist_ok=True); os.makedirs(REPORT, exist_ok=True)
OUT = os.environ.get("OUT_CSV", f"{RESULT}/decoder_dim_sweep.csv")

N_SUB  = int(os.environ.get("N_SUB", 15000))
DIMS   = [int(x) for x in os.environ.get("DIMS", "2,8,32,64").split(",")]
DSETS  = os.environ.get("DATASETS", "cifar10,mnist").split(",")
STEPS  = int(os.environ.get("STEPS", 12000))     # 디코더 학습 스텝
HID    = int(os.environ.get("HIDDEN", 1024))     # 디코더 폭
CH0    = int(os.environ.get("CH0", 256))         # 디코더 시작 채널
SEED   = 42
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CIFAR_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def log(m): print(m, flush=True)

# ---------------------------------------------------------------- 표현
def vit_swag_features(idx):
    """CIFAR 최적 표현 (feature_sweep 에서 purity 0.959). 부분표본만 뽑는다."""
    f = f"{CACHE}/cifar_vitswag_{N_SUB}.npy"
    if os.path.exists(f): return np.load(f)
    w = models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
    net = models.vit_b_16(weights=w).to(dev).eval(); net.heads = nn.Identity()
    ds = datasets.CIFAR10(DATA, train=True, download=True, transform=w.transforms())
    dl = DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=128,
                    shuffle=False, num_workers=0, pin_memory=True)
    outs=[]; t0=time.time()
    with torch.no_grad():
        for xb,_ in dl: outs.append(net(xb.to(dev)).float().cpu().numpy())
    X = np.concatenate(outs).astype(np.float32)
    log(f"  ViT-SWAG 특징 {time.time()-t0:.0f}s dim={X.shape[1]}")
    np.save(f, X); del net; torch.cuda.empty_cache()
    return X

def load_dataset(name):
    """(표현X, 이미지, 라벨, idx, base, rep).

    같은 데이터셋을 **표현만 바꿔서** 돌릴 수 있게 한다 — 'cifar10' 은 ViT-SWAG 특징,
    'cifar10_pixel' 은 raw pixel. purity 와 복원가능성이 상충하는지 보려면
    트레이드오프의 양 끝을 다 재야 한다.
        ViT-SWAG 특징 : purity 0.959 / 복원 불가(probe 10%)
        raw pixel     : purity 0.141 / 복원 ?
    """
    base = name.split("_")[0]
    rep  = "pixel" if (name.endswith("_pixel") or base == "mnist") else "feat"
    tf = transforms.ToTensor()
    ds = (datasets.CIFAR10 if base=="cifar10" else datasets.MNIST)(
        DATA, train=True, download=True, transform=tf)
    y_all = np.array(ds.targets)
    idx = np.sort(np.random.default_rng(SEED).choice(len(ds), min(N_SUB,len(ds)), replace=False))
    raw = ds.data
    raw = raw.numpy() if hasattr(raw,"numpy") else np.asarray(raw)
    img = raw[idx].astype(np.float32)/255.0
    if img.ndim == 3: img = img[:,None]                    # MNIST -> [N,1,28,28]
    else:             img = img.transpose(0,3,1,2)         # CIFAR -> [N,3,32,32]
    y = y_all[idx]
    X = vit_swag_features(idx) if rep=="feat" else img.reshape(len(img),-1)
    return X, img, y, idx, base, rep

# ---------------------------------------------------------------- 디코더
class Dec(nn.Module):
    """z -> 이미지. z 는 저차원이라 Fourier 특징으로 먼저 띄운다
    (MNIST 디코더 UMAPDecoder_v2 와 같은 발상).

    ★ 대역폭을 반드시 1/sqrt(k) 로 줄여야 한다.
      whitened z 에서 std(z@B) = scale*sqrt(k) 이므로 scale 을 고정하면
      k=64 에서 진동이 64 주기까지 올라간다. 커널이 그만큼 좁아지는데
      고차원일수록 표본 간 거리는 멀어지므로 일반화가 완전히 죽는다.
      (실측: 이 버그로 MNIST 가 k=2 probe 81% -> k=8 probe 12% 로 붕괴했다)
      추가로 z 자체를 이어붙여 디코더가 저주파 성분에 직접 접근하게 한다.
    """
    def __init__(self, k, ch, base, n_freq=128, hidden=None):
        super().__init__()
        hidden = hidden or HID
        self.k = k
        self.register_buffer("B", torch.randn(k, n_freq)*(8.0/math.sqrt(k)))
        self.base = base
        self.fc = nn.Sequential(nn.Linear(2*n_freq + k, hidden), nn.SiLU(),
                                nn.Linear(hidden, CH0*base*base), nn.SiLU())
        ups=[]; c=CH0; s=base
        while s < (32 if ch==3 else 28):
            ups += [nn.ConvTranspose2d(c, c//2, 4, 2, 1), nn.GroupNorm(8, c//2), nn.SiLU()]
            c//=2; s*=2
        self.up = nn.Sequential(*ups)
        self.out = nn.Conv2d(c, ch, 3, padding=1)
    def forward(self, z):
        p = 2*math.pi*(z @ self.B)
        h = self.fc(torch.cat([torch.sin(p), torch.cos(p), z], -1))
        h = h.view(-1, CH0, self.base, self.base)
        return torch.sigmoid(self.out(self.up(h)))

def train_decoder(Zw, img, steps=STEPS, bs=256):
    k, ch = Zw.shape[1], img.shape[1]
    base = 4 if ch==3 else 7
    m = Dec(k, ch, base).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-4)
    ds = TensorDataset(torch.tensor(Zw), torch.tensor(img))
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, num_workers=0)
    it = iter(dl); t0=time.time()
    for s in range(steps):
        try: zb, xb = next(it)
        except StopIteration: it = iter(dl); zb, xb = next(it)
        zb, xb = zb.to(dev), xb.to(dev)
        loss = F.mse_loss(m(zb), xb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m, float(loss.item()), round(time.time()-t0,1)

# ---------------------------------------------------------------- 지표
def purity_of(Z, y, q=0.3):
    mu, sd = Z.mean(0,keepdims=True), Z.std(0,keepdims=True)+1e-6
    Zw = ((Z-mu)/sd).astype(np.float32)
    ps=[]
    for c in range(10):
        p = Zw[y==c]; cen = p.mean(0)
        r = float(np.quantile(np.linalg.norm(p-cen,axis=1), q))
        m = np.linalg.norm(Zw-cen,axis=1) <= r
        ps.append(float((y[m]==c).mean()) if m.sum() else np.nan)
    return float(np.nanmean(ps)), float(np.nanmin(ps)), Zw

def var_ratio(rec, real, y):
    """★ 프로토타입 붕괴 지표. 클래스내 픽셀 분산의 비.
    1 이면 실제만큼 다양, 0 이면 클래스마다 한 장으로 뭉갬."""
    rs=[]
    for c in range(10):
        a, b = rec[y==c], real[y==c]
        if len(a)<5: continue
        rs.append(float(a.reshape(len(a),-1).var(0).mean() /
                        max(b.reshape(len(b),-1).var(0).mean(), 1e-12)))
    return float(np.mean(rs))

def make_probe(base, X, y):
    """복원 이미지를 채점할 분류기.
    CIFAR: ViT-SWAG 특징 위 로지스틱 (강한 분류기라 '정확도 함정'이 더 뚜렷해진다)
    MNIST: 기존 clf_unknown.pt"""
    if base == "cifar10":
        lr = LogisticRegression(max_iter=2000, n_jobs=-1).fit(X, y)
        w = models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        net = models.vit_b_16(weights=w).to(dev).eval(); net.heads = nn.Identity()
        norm = transforms.Normalize(w.transforms().mean, w.transforms().std)
        def probe(img_t):
            with torch.no_grad():
                x = F.interpolate(img_t, size=224, mode="bilinear", align_corners=False)
                f = net(norm(x)).float().cpu().numpy()
            return lr.predict(f)
        log(f"  probe(ViT-SWAG+logreg) train acc={lr.score(X,y)*100:.1f}%")
        return probe
    import run_baseline_vs_umap as B
    def probe(img_t):
        with torch.no_grad():
            pr = torch.softmax(B.clf(img_t.view(-1,1,28,28)), 1)[:, :10]
        return pr.argmax(1).cpu().numpy()
    return probe

# ---------------------------------------------------------------- 실행
rows = []
for name in DSETS:
    log(f"\n===== {name} =====")
    X, img, y, idx_all, base, rep = load_dataset(name)
    n_val = 3000
    tr, va = np.arange(len(X))[:-n_val], np.arange(len(X))[-n_val:]
    # 채점기는 항상 ViT-SWAG 기준 (잠재 표현이 무엇이든 복원물은 같은 자로 잰다)
    Xprobe = vit_swag_features(idx_all) if base=="cifar10" else X
    probe = make_probe(base, Xprobe[tr], y[tr])
    real_acc = float((probe(torch.tensor(img[va]).to(dev)) == y[va]).mean()*100)
    log(f"  실제 이미지에서 probe 정확도 {real_acc:.1f}%  (복원 채점의 상한)")

    for k in DIMS:
        t0 = time.time()
        Xi = X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-9) if rep=="feat" else X
        Z = umap.UMAP(n_components=k, metric=("cosine" if rep=="feat" else "euclidean"),
                      n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(Xi)
        pur, pur_min, Zw = purity_of(Z, y)
        m, loss, tsec = train_decoder(Zw[tr], img[tr])
        with torch.no_grad():
            rec = m(torch.tensor(Zw[va]).to(dev)).cpu().numpy()
        mse = float(((rec - img[va])**2).mean())
        acc = float((probe(torch.tensor(rec).to(dev)) == y[va]).mean()*100)
        vr  = var_ratio(rec, img[va], y[va])
        rows.append(dict(dataset=name, rep=rep, dim=k, purity=pur, purity_min=pur_min,
                         val_mse=mse, psnr=10*math.log10(1.0/max(mse,1e-12)),
                         probe_acc=acc, real_acc=real_acc, var_ratio=vr,
                         train_sec=tsec, total_sec=round(time.time()-t0,1)))
        log(f"  k={k:3d} | purity={pur:.3f}(최저{pur_min:.3f})  MSE={mse:.5f} "
            f"PSNR={rows[-1]['psnr']:.1f}dB  probe={acc:5.1f}%  var_ratio={vr:.3f} "
            f"({rows[-1]['total_sec']:.0f}s)")
        pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
        np.save(f"{CACHE}/{name}_k{k}_rec.npy", rec[:64])
        np.save(f"{CACHE}/{name}_k{k}_real.npy", img[va][:64])
        del m; torch.cuda.empty_cache()

log(f"\n저장: {OUT}")
d = pd.DataFrame(rows)
log("\n" + "="*90)
log("차원에 따른 두 곡선 — 교차 구간이 이 방법의 작동 창")
log("="*90)
log("purity   : 반경=클래스 (차원↑ 나빠짐)")
log("var_ratio: 복원 다양성, 1 이 정상 / 0 이 프로토타입 붕괴 (차원↑ 좋아짐)")
log("probe_acc: ★ 지표로 쓰면 안 됨 — 붕괴해도 높게 나온다")
log("")
log(d.round(3).to_string(index=False))
