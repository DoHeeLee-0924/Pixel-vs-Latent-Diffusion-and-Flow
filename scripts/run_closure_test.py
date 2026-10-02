#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""국소 평균 닫힘 — UMAP 잠재 생성이 성립할 조건인가?

배경
----
UMAP 의 inverse_transform 은 본질적으로 '근처 학습 이미지들의 국소 보간' 이다.
디코더(UMAPDecoder)는 그 역변환을 6.6만 쌍으로 흉내내도록 학습된 근사기다.
그렇다면 디코딩 가능성은 곧 **'이웃 m개를 평균내도 그 클래스로 남는가'** 와 같다.

MNIST 는 됐고 CIFAR 는 안 됐다. 그 차이를 이 지표 하나로 설명할 수 있는지 본다.
생성모델·디코더 없이, 잠재좌표와 라벨과 분류기만으로 잰다.

★ 이 스크립트의 목적은 '지표가 결과를 예측하는가' 이다.
  Fashion-MNIST 는 purity 가 MNIST(0.949)와 CIFAR(0.141) 사이(0.665)라
  예측을 먼저 세우고 나중에 속도 실험으로 검증할 수 있는 위치에 있다.

이전 측정은 즉석 계산이라 CSV 도 시드 반복도 없었다. 여기서 둘 다 채운다.

  python3 run_closure_test.py
  DATASETS=fashion python3 run_closure_test.py
"""
import os, time
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
import umap
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms

ROOT="/home/ldh3122/SCLAB_2026FW"; DATA=f"{ROOT}/data"
RESULT=f"{ROOT}/experiment_results"; SAVE=f"{ROOT}/saved_models"
CACHE=f"{ROOT}/eval_cache/closure"; os.makedirs(CACHE,exist_ok=True)
OUT=os.environ.get("OUT_CSV",f"{RESULT}/closure_test.csv")
N_SUB=int(os.environ.get("N_SUB",20000)); N_Q=int(os.environ.get("N_Q",2000))
MS=[1,2,4,8,16,32]; REPS=[0,1,2]                     # 질의 표본 3회 반복 → 오차막대
DSETS=os.environ.get("DATASETS","mnist,fashion,cifar10").split(",")
dev=torch.device("cuda")
def log(m): print(m,flush=True)

# ------------------------------------------------------------ 데이터
def load(name):
    ds={"mnist":datasets.MNIST,"fashion":datasets.FashionMNIST,
        "cifar10":datasets.CIFAR10}[name](DATA,train=True,download=True)
    raw=ds.data; raw=raw.numpy() if hasattr(raw,"numpy") else np.asarray(raw)
    im=raw.astype(np.float32)/255.0
    im=im[:,None] if im.ndim==3 else im.transpose(0,3,1,2)
    return im, np.array(ds.targets)

# ------------------------------------------------------------ 분류기
class SmallCNN(nn.Module):
    def __init__(s,ch=1):
        super().__init__()
        s.net=nn.Sequential(nn.Conv2d(ch,32,3,padding=1),nn.ReLU(),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(128*7*7,256),nn.ReLU(),nn.Linear(256,10))
    def forward(s,x): return s.net(x)

def get_probe(name, im, y):
    """실제 이미지로 학습한 분류기. 평균 이미지를 채점하는 데 쓴다."""
    if name=="cifar10":                                # ViT-SWAG + 로지스틱 (기존과 동일)
        w=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        net=models.vit_b_16(weights=w).to(dev).eval(); net.heads=nn.Identity()
        norm=transforms.Normalize(w.transforms().mean,w.transforms().std)
        def feats(t):
            out=[]
            with torch.no_grad():
                for i in range(0,len(t),32):
                    xb=F.interpolate(torch.as_tensor(t[i:i+32]).to(dev),224,
                                     mode="bilinear",align_corners=False)
                    out.append(net(norm(xb)).float().cpu().numpy())
            return np.concatenate(out)
        f=f"{CACHE}/cifar_probefeat.npy"
        Fm=np.load(f) if os.path.exists(f) else feats(torch.tensor(im[:12000]))
        if not os.path.exists(f): np.save(f,Fm)
        lr=LogisticRegression(max_iter=2000,n_jobs=-1).fit(Fm,y[:12000])
        return lambda t: lr.predict(feats(t))
    if name=="mnist":                                  # 기존 clf_unknown.pt 재사용
        import run_baseline_vs_umap as B
        def p(t):
            with torch.no_grad():
                return torch.softmax(B.clf(torch.as_tensor(t).to(dev).view(-1,1,28,28)),1)[:,:10].argmax(1).cpu().numpy()
        return p
    # fashion: 작은 CNN 을 직접 학습 (캐시)
    ck=f"{SAVE}/clf_{name}.pt"; m=SmallCNN(im.shape[1]).to(dev)
    if os.path.exists(ck): m.load_state_dict(torch.load(ck,map_location=dev))
    else:
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
        dl=DataLoader(TensorDataset(torch.tensor(im),torch.tensor(y,dtype=torch.long)),
                      batch_size=256,shuffle=True)
        t0=time.time()
        for ep in range(6):
            for xb,yb in dl:
                loss=F.cross_entropy(m(xb.to(dev)),yb.to(dev))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.save(m.state_dict(),ck); log(f"  [{name}] 분류기 학습 {time.time()-t0:.0f}s")
    m.eval()
    def p(t):
        with torch.no_grad():
            return m(torch.as_tensor(t).to(dev)).argmax(1).cpu().numpy()
    return p

# ------------------------------------------------------------ 실행
rows=[]
for name in DSETS:
    log(f"\n===== {name} =====")
    im,y=load(name)
    idx=np.random.default_rng(0).choice(len(im),min(N_SUB,len(im)),replace=False)
    im,y=im[idx],y[idx]
    fz=f"{CACHE}/{name}_Z_{N_SUB}.npy"
    if os.path.exists(fz): Z=np.load(fz)
    else:
        t0=time.time()
        Z=umap.UMAP(n_components=2,n_neighbors=15,min_dist=0.1,random_state=42
                    ).fit_transform(im.reshape(len(im),-1))
        np.save(fz,Z); log(f"  UMAP {time.time()-t0:.0f}s")
    probe=get_probe(name,im,y)

    # 참고: 반경 공 순도 (같은 잠재에서)
    mu,sd=Z.mean(0,keepdims=True),Z.std(0,keepdims=True)+1e-6; Zw=(Z-mu)/sd
    pur=[]
    for c in range(10):
        p_=Zw[y==c]; cen=p_.mean(0)
        r=float(np.quantile(np.linalg.norm(p_-cen,axis=1),0.3))
        msk=np.linalg.norm(Zw-cen,axis=1)<=r
        pur.append(float((y[msk]==c).mean()) if msk.sum() else np.nan)
    purity=float(np.nanmean(pur))

    nn_=NearestNeighbors(n_neighbors=max(MS)).fit(Z)
    for rep in REPS:
        q=np.random.default_rng(100+rep).choice(len(Z),N_Q,replace=False)
        _,ind=nn_.kneighbors(Z[q])
        for m_ in MS:
            avg=im[ind[:,:m_]].mean(1)                     # 이웃 m개 평균
            acc=float((probe(avg)==y[q]).mean()*100)
            rows.append(dict(dataset=name,rep=rep,m=m_,accuracy=acc,purity_q03=purity))
        log(f"  rep{rep}: " + "  ".join(
            f"m={m_}:{[r for r in rows if r['dataset']==name and r['rep']==rep and r['m']==m_][0]['accuracy']:.1f}%"
            for m_ in MS))
    pd.DataFrame(rows).to_csv(OUT,index=False,encoding="utf-8-sig")

d=pd.DataFrame(rows)
log(f"\n저장: {OUT}")
piv=d.pivot_table(index="dataset",columns="m",values="accuracy",aggfunc="mean").round(1)
std=d.pivot_table(index="dataset",columns="m",values="accuracy",aggfunc="std").round(2)
log("\n=== 국소 평균 닫힘: 이웃 m개 평균 후 분류 정확도 (%) ===")
log(piv.reindex([x for x in DSETS if x in piv.index]).to_string())
log("\n(3회 반복 표준편차)")
log(std.reindex([x for x in DSETS if x in std.index]).to_string())
log("\n=== 요약 ===")
for n in [x for x in DSETS if x in piv.index]:
    a1,a32=piv.loc[n,1],piv.loc[n,32]
    p=d[d.dataset==n].purity_q03.iloc[0]
    log(f"  {n:9s} purity {p:.3f} | m=1 {a1:5.1f}% → m=32 {a32:5.1f}%  (낙차 {a1-a32:5.1f}%p, 유지율 {a32/a1*100:4.1f}%)")
