#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CIFAR — purity 가 높은 클래스는 디코딩도 잘 되는가?

배경
----
CIFAR 는 표현을 ViT-SWAG 특징으로 바꾸면 ball purity 가 0.959 까지 오른다
(raw pixel 0.142). 클래스별로도 전부 0.885 이상이다. 그런데 **디코딩은
여전히 16.7%** 다 (상한 91.4%).

집계값만 보면 "purity 는 높은데 디코딩이 안 된다" 인데, **클래스 수준에서도
그런지**는 안 재봤다. purity 가 특히 높은 클래스(airplane 0.991, horse 0.987)
는 디코딩도 잘 될 수 있다.

가설
----
안 될 것이다. ViT 특징은 **의미만 남기고 외형을 버리므로** 모든 클래스가
똑같이 복원 정보를 잃는다. 즉 클래스별 디코딩 정확도는 **낮게 균일**하고
purity 와 **상관이 없을** 것이다.

반대로 상관이 나오면 "purity 가 높은 클래스는 살릴 수 있다" 는 뜻이므로
부분적 적용 가능성이 열린다.

  python3 run_cifar_perclass_decode.py
"""
import os, sys, math, time
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms

ROOT="/home/ldh3122/SCLAB_2026FW"; DATA=f"{ROOT}/data"
RESULT=f"{ROOT}/experiment_results"; CACHE=f"{ROOT}/eval_cache/premise_umap"
OUT=os.environ.get("OUT_CSV", f"{RESULT}/cifar_perclass_decode.csv")
N_SUB=20000; STEPS=int(os.environ.get("STEPS",20000))
NAMES=["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
dev=torch.device("cuda")
def log(m): print(m,flush=True)

# --- 데이터: premise_diagnostics 가 캐시한 것과 동일 규칙 ---
ds=datasets.CIFAR10(DATA,train=True,download=True)
img=np.asarray(ds.data).astype(np.float32).transpose(0,3,1,2)/255.0
lab=np.array(ds.targets)
idx=np.random.default_rng(0).choice(len(img),N_SUB,replace=False)   # 캐시와 동일 (정렬 안 함)
img,lab=img[idx],lab[idx]
Z=np.load(f"{CACHE}/cifar10_feat_Z_{N_SUB}.npy")                    # ViT-SWAG → UMAP2
yz=np.load(f"{CACHE}/cifar10_feat_y_{N_SUB}.npy")
assert (yz==lab).all(), "캐시 라벨과 불일치"
mu,sd=Z.mean(0,keepdims=True),Z.std(0,keepdims=True)+1e-6
Zw=torch.tensor((Z-mu)/sd,dtype=torch.float32); Xt=torch.tensor(img)

# --- 클래스별 ball purity (q=0.3) ---
Zn=Zw.numpy(); pur={}
for c in range(10):
    p=Zn[lab==c]; cen=p.mean(0)
    r=float(np.quantile(np.linalg.norm(p-cen,axis=1),0.3))
    m=np.linalg.norm(Zn-cen,axis=1)<=r
    pur[c]=float((lab[m]==c).mean())

# --- 채점기: ViT-SWAG + 로지스틱 ---
w=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
vit=models.vit_b_16(weights=w).to(dev).eval(); vit.heads=nn.Identity()
norm=transforms.Normalize(w.transforms().mean,w.transforms().std)
@torch.no_grad()
def feats(t):
    o=[]
    for i in range(0,len(t),64):
        x=F.interpolate(torch.as_tensor(t[i:i+64]).to(dev),224,mode="bilinear",align_corners=False)
        o.append(vit(norm(x)).float().cpu().numpy())
    return np.concatenate(o)
ntr=N_SUB-3000
lr=LogisticRegression(max_iter=2000,n_jobs=-1).fit(feats(Xt[:12000]),lab[:12000])
probe=lambda t: lr.predict(feats(t))
real_acc={c: float((probe(Xt[ntr:][lab[ntr:]==c])==c).mean()*100) for c in range(10)}
log(f"[probe] 실제 이미지 전체 {np.mean(list(real_acc.values())):.1f}%")

# --- 디코더 (decoder_dim_sweep 과 동일 구조, 대역폭 1/sqrt(k) 보정 포함) ---
class Dec(nn.Module):
    def __init__(s,k,ch,base,nf=128,hidden=1024):
        super().__init__(); s.k=k
        s.register_buffer("B",torch.randn(k,nf)*(8.0/math.sqrt(k)))
        s.base=base
        s.fc=nn.Sequential(nn.Linear(2*nf+k,hidden),nn.SiLU(),
                           nn.Linear(hidden,256*base*base),nn.SiLU())
        ups=[]; c=256; sz=base
        while sz<32:
            ups+=[nn.ConvTranspose2d(c,c//2,4,2,1),nn.GroupNorm(8,c//2),nn.SiLU()]; c//=2; sz*=2
        s.up=nn.Sequential(*ups); s.out=nn.Conv2d(c,ch,3,padding=1)
    def forward(s,z):
        p=2*math.pi*(z@s.B)
        h=s.fc(torch.cat([torch.sin(p),torch.cos(p),z],-1)).view(-1,256,s.base,s.base)
        return torch.sigmoid(s.out(s.up(h)))

m=Dec(2,3,4).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
dl=DataLoader(TensorDataset(Zw[:ntr],Xt[:ntr]),batch_size=256,shuffle=True,drop_last=True)
it=iter(dl); t0=time.time()
for s_ in range(STEPS):
    try: zb,xb=next(it)
    except StopIteration: it=iter(dl); zb,xb=next(it)
    loss=F.mse_loss(m(zb.to(dev)),xb.to(dev))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
m.eval(); log(f"[dec] 학습 {time.time()-t0:.0f}s")

with torch.no_grad():
    rec=torch.cat([m(Zw[ntr:][i:i+512].to(dev)).cpu() for i in range(0,3000,512)]).numpy()
yv=lab[ntr:]
pred=probe(rec)

rows=[]
for c in range(10):
    sel=yv==c
    rows.append(dict(cls=c,name=NAMES[c],purity=pur[c],
                     실제=real_acc[c], 복원=float((pred[sel]==c).mean()*100), n=int(sel.sum())))
d=pd.DataFrame(rows).sort_values("purity",ascending=False)
d.to_csv(OUT,index=False,encoding="utf-8-sig")
print("\n"+"="*66); print("CIFAR — 클래스별 purity vs 디코딩 정확도"); print("="*66)
print(d.round(3).to_string(index=False))
r,p=stats.pearsonr(d.purity,d.복원)
rs,ps=stats.spearmanr(d.purity,d.복원)
print(f"\n  purity ↔ 복원정확도  Pearson r={r:+.3f} (p={p:.3f})   Spearman ρ={rs:+.3f} (p={ps:.3f})")
print(f"  복원정확도 범위 {d.복원.min():.1f}~{d.복원.max():.1f}%  (평균 {d.복원.mean():.1f}%, 상한 {d.실제.mean():.1f}%)")
print(f"\n  → {'purity 높은 클래스가 디코딩도 잘 됨 (부분 적용 가능성)' if p<0.05 and r>0.5 else 'purity 와 디코딩은 무관 — 모든 클래스가 똑같이 외형 정보를 잃음'}")
print(f"\n저장: {OUT}")
