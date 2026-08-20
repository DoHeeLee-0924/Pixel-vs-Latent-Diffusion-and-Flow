#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AE 잠재 — UMAP 대신 '복원이 설계상 보장되는' 잠재를 쓰면 되는가?

왜
--
UMAP 잠재에서 CIFAR 이미지 복원이 실패했다 (probe 15%, 상한 91%).
원인은 표현도 차원도 아니었다 — UMAP 은 **이웃 관계 보존**만 최적화하고
복원 정보를 담을 이유가 애초에 없다. 가역 압축이 아니다.
MNIST 가 됐던 건 내재 차원이 낮아서 생긴 예외다.

AE 는 복원 오차를 **직접** 최소화하므로 디코더가 설계상 보장된다.
(latent diffusion 이 전부 VAE 잠재를 쓰지 UMAP 을 안 쓰는 이유)

그런데 이게 문제를 다 푸는 건 아니다. 이 프로젝트의 방법들
(코어 학습 / truncation / center guidance) 은 전부 '반경 = 클래스' 에 의존하는데,
AE 잠재는 **외형(색·텍스처·배치)** 기준으로 조직되지 클래스 기준이 아니다.
그래서 purity 가 낮을 수 있다. 그걸 재는 것이 이 스크립트다.

    UMAP + ViT 특징 : 복원 ✗ / purity 0.959
    UMAP + raw pixel: 복원 ✗ / purity 0.141
    AE 잠재         : 복원 ✓(설계상) / purity ?

  python3 run_ae_latent.py
  DIMS=64 DATASETS=cifar10 EPOCHS=10 python3 run_ae_latent.py
"""
import os, time, math
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
import umap
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms

ROOT="/home/ldh3122/SCLAB_2026FW"; DATA=f"{ROOT}/data"
RESULT=f"{ROOT}/experiment_results"; REPORT=f"{ROOT}/report_outputs"
CACHE=f"{ROOT}/eval_cache/ae_latent"; os.makedirs(CACHE,exist_ok=True)
OUT=os.environ.get("OUT_CSV", f"{RESULT}/ae_latent.csv")
DIMS=[int(x) for x in os.environ.get("DIMS","16,64,256").split(",")]
DSETS=os.environ.get("DATASETS","cifar10,mnist").split(",")
EPOCHS=int(os.environ.get("EPOCHS",20)); SEED=42
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
def log(m): print(m,flush=True)

# ------------------------------------------------------------------ 데이터
def load(name):
    ds=(datasets.CIFAR10 if name=="cifar10" else datasets.MNIST)(
        DATA,train=True,download=True,transform=transforms.ToTensor())
    raw=ds.data; raw=raw.numpy() if hasattr(raw,"numpy") else np.asarray(raw)
    img=raw.astype(np.float32)/255.0
    img=img[:,None] if img.ndim==3 else img.transpose(0,3,1,2)
    return img, np.array(ds.targets)

# ------------------------------------------------------------------ AE
class AE(nn.Module):
    """평범한 conv AE. 잠재는 k 차원 벡터 (UMAP 잠재와 같은 조건으로 비교하려고
    공간 구조 없는 flat 벡터로 맞췄다)."""
    def __init__(self, ch, size, k, w=64):
        super().__init__()
        n_down = 3 if size==32 else 2                 # 32->4, 28->7
        enc=[]; c=ch
        for i in range(n_down):
            enc += [nn.Conv2d(c, w*(2**i), 4, 2, 1), nn.GroupNorm(8, w*(2**i)), nn.SiLU()]
            c = w*(2**i)
        self.enc=nn.Sequential(*enc); self.s=size//(2**n_down); self.c=c
        self.to_z=nn.Linear(c*self.s*self.s, k)
        self.from_z=nn.Linear(k, c*self.s*self.s)
        dec=[]
        for i in reversed(range(n_down)):
            o = w*(2**(i-1)) if i>0 else w
            dec += [nn.ConvTranspose2d(c, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU()]
            c = o
        self.dec=nn.Sequential(*dec); self.out=nn.Conv2d(c, ch, 3, padding=1)
    def encode(self,x): return self.to_z(self.enc(x).flatten(1))
    def decode(self,z):
        h=self.from_z(z).view(-1,self.c,self.s,self.s)
        return torch.sigmoid(self.out(self.dec(h)))
    def forward(self,x): return self.decode(self.encode(x))

def train_ae(img, k, epochs=EPOCHS, bs=256):
    ch,size=img.shape[1],img.shape[2]
    m=AE(ch,size,k).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
    dl=DataLoader(TensorDataset(torch.tensor(img)),batch_size=bs,shuffle=True,drop_last=True)
    t0=time.time()
    for ep in range(epochs):
        for (xb,) in dl:
            xb=xb.to(dev,non_blocking=True)
            loss=F.mse_loss(m(xb),xb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m, round(time.time()-t0,1)

# ------------------------------------------------------------------ 지표
def purity_of(Z,y,q=0.3):
    mu,sd=Z.mean(0,keepdims=True),Z.std(0,keepdims=True)+1e-6
    Zw=((Z-mu)/sd).astype(np.float32); ps=[]
    for c in sorted(np.unique(y).tolist()):
        p=Zw[y==c]; cen=p.mean(0)
        r=float(np.quantile(np.linalg.norm(p-cen,axis=1),q))
        m=np.linalg.norm(Zw-cen,axis=1)<=r
        ps.append(float((y[m]==c).mean()) if m.sum() else np.nan)
    return float(np.nanmean(ps)), float(np.nanmin(ps))

def make_probe(name, img, y):
    """복원물 채점기. CIFAR=ViT-SWAG+logreg, MNIST=clf_unknown.pt (앞 실험과 동일)."""
    if name=="cifar10":
        w=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        net=models.vit_b_16(weights=w).to(dev).eval(); net.heads=nn.Identity()
        norm=transforms.Normalize(w.transforms().mean,w.transforms().std)
        def feats(t):
            out=[]
            with torch.no_grad():
                for i in range(0,len(t),256):
                    x=F.interpolate(t[i:i+256].to(dev),size=224,mode="bilinear",align_corners=False)
                    out.append(net(norm(x)).float().cpu().numpy())
            return np.concatenate(out)
        n=min(12000,len(img))
        lr=LogisticRegression(max_iter=2000,n_jobs=-1).fit(feats(torch.tensor(img[:n])),y[:n])
        return lambda t: lr.predict(feats(t))
    import run_baseline_vs_umap as B
    def probe(t):
        with torch.no_grad():
            return torch.softmax(B.clf(t.to(dev).view(-1,1,28,28)),1)[:,:10].argmax(1).cpu().numpy()
    return probe

# ------------------------------------------------------------------ 실행
rows=[]
for name in DSETS:
    log(f"\n===== {name} =====")
    img,y=load(name)
    n_val=5000; tr,va=np.arange(len(img))[:-n_val],np.arange(len(img))[-n_val:]
    probe=make_probe(name,img[tr],y[tr])
    real=float((probe(torch.tensor(img[va]))==y[va]).mean()*100)
    log(f"  실제 이미지 probe {real:.1f}%  (상한)")
    for k in DIMS:
        m,tsec=train_ae(img[tr],k)
        m.eval()
        with torch.no_grad():
            Zva=[]; rec=[]
            for i in range(0,len(va),512):
                xb=torch.tensor(img[va][i:i+512]).to(dev)
                z=m.encode(xb); Zva.append(z.cpu().numpy()); rec.append(m.decode(z).cpu().numpy())
            Zva=np.concatenate(Zva); rec=np.concatenate(rec)
            Ztr=[]
            for i in range(0,len(tr),512):
                Ztr.append(m.encode(torch.tensor(img[tr][i:i+512]).to(dev)).cpu().numpy())
            Ztr=np.concatenate(Ztr)
        Z=np.concatenate([Ztr,Zva]); yz=np.concatenate([y[tr],y[va]])
        mse=float(((rec-img[va])**2).mean())
        acc=float((probe(torch.tensor(rec))==y[va]).mean()*100)
        pur,pur_min=purity_of(Z,yz)
        # 시각화/비교용: AE 잠재를 다시 UMAP-2D 로 내렸을 때의 purity
        sub=np.random.default_rng(0).choice(len(Z),min(15000,len(Z)),replace=False)
        Z2=umap.UMAP(n_components=2,n_neighbors=15,min_dist=0.1,random_state=SEED).fit_transform(Z[sub])
        pur2,pur2_min=purity_of(Z2,yz[sub])
        rows.append(dict(dataset=name,latent="AE",dim=k,
                         val_mse=mse,psnr=10*math.log10(1/max(mse,1e-12)),
                         probe_acc=acc,real_acc=real,
                         purity_ae=pur,purity_ae_min=pur_min,
                         purity_umap2=pur2,purity_umap2_min=pur2_min,train_sec=tsec))
        log(f"  k={k:4d} | PSNR={rows[-1]['psnr']:5.1f}dB  probe={acc:5.1f}%/{real:.1f}%  "
            f"purity(AE)={pur:.3f}  purity(AE→UMAP2)={pur2:.3f}  ({tsec:.0f}s)")
        pd.DataFrame(rows).to_csv(OUT,index=False,encoding="utf-8-sig")
        np.save(f"{CACHE}/{name}_k{k}_rec.npy",rec[:64]); np.save(f"{CACHE}/{name}_k{k}_real.npy",img[va][:64])
        del m; torch.cuda.empty_cache()

log(f"\n저장: {OUT}")
d=pd.DataFrame(rows)
log("\n"+"="*92)
log("AE 잠재 vs UMAP 잠재 — 복원은 보장되는가, 그리고 반경=클래스는 남는가")
log("="*92)
log(d.round(3).to_string(index=False))
