#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""축소법 × 차원 — 잠재 확산의 이점은 UMAP 때문인가, 아니면 '작은 잠재' 때문인가.

가설
----
잠재 경로가 빠른 이유는 UMAP 이 특별해서가 아니라 **차원이 작아 확산모델이 싸기** 때문이다.
(실측: 생성 0.261 s/1000 중 확산 0.257s, 디코더 0.004s)
그렇다면 **디코더가 제대로 되는 다른 축소법**을 쓰면 이점은 유지되고 병목만 사라진다.

UMAP 의 문제는 가역압축이 아니라는 것이다. 디코더가 국소 평균기가 되어
천장이 생기고(MNIST 92.4 / Fashion 66.3 / CIFAR 13.3%), 디코더 개선 5전 5패했다.

비교할 축소법
    umap : 현재 방식. 학습된 근사 디코더. (대조군)
    pca  : 선형. **역변환이 행렬곱 하나로 정확**하고 사실상 공짜.
           "복원 가능한 축소법이면 되는가" 를 가장 깨끗하게 검정한다.
    ae   : 복원 오차를 직접 최소화. 표준 latent diffusion 방식.

같이 보는 것
    λ=0 vs λ=6 — center guidance 가 정말 필요한가.
    UMAP 에서는 필수였다(84.6→97.4%). 그 이유가 '디코더가 잘 되는 구역으로 밀기' 였다면,
    디코더가 어디서나 잘 되는 AE/PCA 에서는 **불필요해야 한다.**

  python3 run_reducer_sweep.py --dataset mnist
"""
import argparse, os, time, math, sys
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset
sys.argv=[sys.argv[0]]+sys.argv[1:]
import run_baseline_vs_umap as B
SAVE, RESULT, dev = B.SAVE, B.RESULT, B.device
CACHE=f"{B.ROOT}/eval_cache/reducer"; os.makedirs(CACHE,exist_ok=True)
MAX_STEPS=int(os.environ.get("MAX_STEPS",50000))
def log(m): print(m,flush=True)

# ───────────────────────── 데이터 / 분류기
def load(ds):
    from torchvision import datasets
    if ds=="mnist":
        d=datasets.MNIST(f"{B.ROOT}/data",train=True,download=True)
        X=d.data.numpy().reshape(-1,784).astype(np.float32)/255.0; y=np.array(d.targets)
        def cls(im):
            with torch.no_grad():
                return torch.cat([torch.softmax(B.clf(torch.as_tensor(im[i:i+512]).to(dev).view(-1,1,28,28)),1)[:,:10].argmax(1).cpu()
                                  for i in range(0,len(im),512)]).numpy()
    else:
        import run_fashion_pipeline as FP
        X=np.load(f"{SAVE}/X_train_fashion.npy"); y=np.load(f"{SAVE}/y_train_fashion.npy")
        c=FP.SmallCNN().to(dev); c.load_state_dict(torch.load(f"{SAVE}/clf_fashion.pt",map_location=dev)); c.eval()
        def cls(im):
            with torch.no_grad():
                return torch.cat([c(torch.as_tensor(im[i:i+512]).to(dev).view(-1,1,28,28)).argmax(1).cpu()
                                  for i in range(0,len(im),512)]).numpy()
    return X,y,cls

# ───────────────────────── 축소법들
class AE(nn.Module):
    def __init__(s,k,w=64):
        super().__init__()
        s.e=nn.Sequential(nn.Conv2d(1,w,4,2,1),nn.GroupNorm(8,w),nn.SiLU(),      # 14
                          nn.Conv2d(w,w*2,4,2,1),nn.GroupNorm(8,w*2),nn.SiLU(),  # 7
                          nn.Flatten(),nn.Linear(w*2*7*7,k))
        s.d0=nn.Linear(k,w*2*7*7); s.w=w
        s.d=nn.Sequential(nn.GroupNorm(8,w*2),nn.SiLU(),
                          nn.ConvTranspose2d(w*2,w,4,2,1),nn.GroupNorm(8,w),nn.SiLU(),
                          nn.ConvTranspose2d(w,w,4,2,1),nn.GroupNorm(8,w),nn.SiLU(),
                          nn.Conv2d(w,1,3,padding=1))
    def enc(s,x): return s.e(x.view(-1,1,28,28))
    def dec(s,z): return torch.sigmoid(s.d(s.d0(z).view(-1,s.w*2,7,7))).flatten(1)

def get_latent(ds,red,k,X,y):
    """(Z, decode_fn, 준비시간). decode_fn: whitened z -> 이미지 [N,784]"""
    if red=="umap":
        Z=np.load(f"{SAVE}/Z_train.npy") if ds=="mnist" else np.load(f"{SAVE}/Z_train_fashion.npy")
        mu,sd=((np.load(f"{SAVE}/z_mu.npy"),np.load(f"{SAVE}/z_std.npy")) if ds=="mnist"
               else (np.load(f"{SAVE}/z_mu_fashion.npy"),np.load(f"{SAVE}/z_std_fashion.npy")))
        Zw=((Z-mu)/sd).astype(np.float32)
        if ds=="mnist":
            d=B.UMAPDecoder().to(dev); d.load_state_dict(torch.load(f"{SAVE}/UMAPDecoder_v2_kl_wkl0p05.pt",map_location=dev))
        else:
            import run_fashion_pipeline as FP
            d=FP.Dec().to(dev); d.load_state_dict(torch.load(f"{SAVE}/FashionDecoder_wkl0p05.pt",map_location=dev))
        d.eval()
        return Zw, (lambda z: d(z)), 0.0
    if red=="pca":
        f=f"{CACHE}/{ds}_pca{k}.npz"
        t0=time.time()
        if os.path.exists(f):
            z=np.load(f); Z,comp,mean=z["Z"],z["comp"],z["mean"]; prep=float(z["sec"])
        else:
            p=PCA(n_components=k,random_state=0).fit(X); Z=p.transform(X)
            comp,mean=p.components_.astype(np.float32),p.mean_.astype(np.float32)
            prep=time.time()-t0; np.savez(f,Z=Z,comp=comp,mean=mean,sec=prep)
        mu,sd=Z.mean(0,keepdims=True),Z.std(0,keepdims=True)+1e-9
        Zw=((Z-mu)/sd).astype(np.float32)
        C=torch.tensor(comp,device=dev); M=torch.tensor(mean,device=dev)
        MU=torch.tensor(mu,dtype=torch.float32,device=dev); SD=torch.tensor(sd,dtype=torch.float32,device=dev)
        return Zw, (lambda z: ((z*SD+MU)@C+M).clamp(0,1)), prep
    # ae
    f=f"{CACHE}/{ds}_ae{k}.pt"
    m=AE(k).to(dev); prep=0.0
    if os.path.exists(f): m.load_state_dict(torch.load(f,map_location=dev))
    else:
        opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
        Xt=torch.tensor(X); dl=DataLoader(TensorDataset(Xt),batch_size=256,shuffle=True,drop_last=True)
        t0=time.time()
        for ep in range(25):
            for (xb,) in dl:
                xb=xb.to(dev,non_blocking=True)
                l=F.mse_loss(m.dec(m.enc(xb)),xb)
                opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        prep=time.time()-t0; torch.save(m.state_dict(),f)
    m.eval()
    with torch.no_grad():
        Z=torch.cat([m.enc(torch.tensor(X[i:i+512]).to(dev)).cpu() for i in range(0,len(X),512)]).numpy()
    mu,sd=Z.mean(0,keepdims=True),Z.std(0,keepdims=True)+1e-9
    MU=torch.tensor(mu,dtype=torch.float32,device=dev); SD=torch.tensor(sd,dtype=torch.float32,device=dev)
    return ((Z-mu)/sd).astype(np.float32), (lambda z: m.dec(z*SD+MU)), prep

# ───────────────────────── 확산 (RF) + 평가
class MLP(nn.Module):
    def __init__(s,k,emb=128,h=512):
        super().__init__(); s.emb=emb
        s.y=nn.Embedding(10,emb); s.t=nn.Sequential(nn.Linear(emb,emb),nn.SiLU(),nn.Linear(emb,emb))
        s.net=nn.Sequential(nn.Linear(k+emb,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,k))
    def forward(s,z,t,y): return s.net(torch.cat([z,s.t(B.sinusoidal_emb(t,s.emb)+s.y(y))],1))

def train_rf(Zw,y,lam,steps=MAX_STEPS,bs=256,seed=0):
    k=Zw.shape[1]; m=MLP(k).to(dev); ema=B.EMA(m,0.999)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
    cs=[];rs=[]
    for d in range(10):
        p=Zw[y==d]; c=p.mean(0); cs.append(c); rs.append(float(np.quantile(np.linalg.norm(p-c,axis=1),0.9)))
    ct=torch.tensor(np.stack(cs),dtype=torch.float32,device=dev); rt=torch.tensor(np.array(rs),dtype=torch.float32,device=dev)
    Zt=torch.tensor(Zw); Yt=torch.tensor(y,dtype=torch.long)
    torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
    for s in range(steps):
        i=torch.randint(0,len(Zt),(bs,)); x=Zt[i].to(dev); yy=Yt[i].to(dev)
        x0=torch.randn_like(x); tt=torch.rand(bs,device=dev); tv=tt.view(-1,1)
        xr=(1-tv)*x0+tv*x; vh=m(xr,tt,yy); l=F.mse_loss(vh,x-x0)
        if lam>0:
            lm=B.center_lambda_schedule(s+1,steps,lam)
            if lm>0: l=l+lm*B.center_guidance_loss(xr+(1-tv)*vh,yy,ct,rt)
        opt.zero_grad(set_to_none=True); l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); ema.update(m)
    e=MLP(k).to(dev); ema.copy_to(e); e.eval()
    return e, time.time()-t0

def train_ddpm(Zw,y,lam,steps=MAX_STEPS,bs=256,seed=0):
    """잠재 공간 DDPM — train_rf 와 완전히 같은 조건에서 목적함수만 바꾼다.

    비교의 두 축(공간 x 생성기)을 분리하려면 잠재에도 DDPM 이 있어야 한다.
    모델·최적화기·EMA·center guidance 스케줄은 train_rf 와 동일하게 두고,
    바뀌는 것은 (a) 잡음 주입 방식과 (b) 목적지 추정식뿐이다.
    """
    k=Zw.shape[1]; m=MLP(k).to(dev); ema=B.EMA(m,0.999)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
    cs=[];rs=[]
    for d in range(10):
        p=Zw[y==d]; c=p.mean(0); cs.append(c); rs.append(float(np.quantile(np.linalg.norm(p-c,axis=1),0.9)))
    ct=torch.tensor(np.stack(cs),dtype=torch.float32,device=dev); rt=torch.tensor(np.array(rs),dtype=torch.float32,device=dev)
    Zt=torch.tensor(Zw); Yt=torch.tensor(y,dtype=torch.long)
    ab=B.abar.to(dev)
    torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
    for s in range(steps):
        i=torch.randint(0,len(Zt),(bs,)); x=Zt[i].to(dev); yy=Yt[i].to(dev)
        ti=torch.randint(0,B.T,(bs,),device=dev); eps=torch.randn_like(x)
        a=ab[ti].view(-1,1)
        xt=torch.sqrt(a)*x+torch.sqrt(1-a)*eps
        eh=m(xt,ti.float()/(B.T-1),yy); l=F.mse_loss(eh,eps)
        if lam>0:
            lm=B.center_lambda_schedule(s+1,steps,lam)
            if lm>0:
                z0=(xt-torch.sqrt(1-a)*eh)/torch.sqrt(a)     # DDPM 의 목적지 추정
                l=l+lm*B.center_guidance_loss(z0,yy,ct,rt)
        opt.zero_grad(set_to_none=True); l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); ema.update(m)
    e=MLP(k).to(dev); ema.copy_to(e); e.eval()
    return e, time.time()-t0


@torch.no_grad()
def sample_ddpm(m,y,k,steps=150):
    """k 차원 DDIM. B.ddim_latent 는 2차원 고정이라 여기서 일반화한다."""
    ab=B.abar.to(dev)
    z=torch.randn(y.size(0),k,device=dev)
    idx=torch.linspace(B.T-1,0,steps,device=dev).long()
    for i in range(len(idx)-1):
        ti,tj=idx[i].item(),idx[i+1].item()
        a_t=ab[ti].view(1,1); a_s=ab[tj].view(1,1)
        eh=m(z,torch.full((y.size(0),),ti/(B.T-1),device=dev),y)
        z0=(z-torch.sqrt(1-a_t)*eh)/torch.sqrt(a_t)
        z=torch.sqrt(a_s)*z0+torch.sqrt(1-a_s)*eh
    return z


@torch.no_grad()
def sample(m,y,k,nfe=80):
    z=torch.randn(y.size(0),k,device=dev); dt=1.0/nfe
    for i in range(nfe):
        t0=torch.full((y.size(0),),i*dt,device=dev); k1=m(z,t0,y)
        t1=torch.full((y.size(0),),(i+1)*dt,device=dev); k2=m(z+dt*k1,t1,y)
        z=z+0.5*dt*(k1+k2)
    return z

def main(a):
    X,y,cls=load(a.dataset)
    sfx = "" if a.seed==0 and not a.only else f"_seed{a.seed}"
    out=f"{RESULT}/reducer_sweep_{a.dataset}{sfx}.csv"
    rows=pd.read_csv(out,encoding="utf-8-sig").to_dict("records") if os.path.exists(out) else []
    done={(r["reducer"],r["k"],r["lam"]) for r in rows}
    if a.only:                       # 예: "ae:32" → 그 조건만
        CONDS=[(t.split(":")[0],int(t.split(":")[1])) for t in a.only.split(",")]
    else:
        CONDS=[("umap",2)]+[("pca",k) for k in (2,8,32)]+[("ae",k) for k in (2,8,32)]
    for red,k in CONDS:
        Zw=dec=None
        for lam in (0.0,6.0):
            if (red,k,lam) in done: log(f"[SKIP] {red}{k} λ={lam:g}"); continue
            if Zw is None:
                Zw,dec,prep=get_latent(a.dataset,red,k,X,y)
                # 복원 천장 (실제 latent 왕복)
                with torch.no_grad():
                    rc=torch.cat([dec(torch.tensor(Zw[i:i+512]).to(dev)).cpu() for i in range(0,20000,512)]).numpy()
                ceil=float((cls(rc)==y[:len(rc)]).mean()*100)
                log(f"\n=== {red} k={k} | 준비 {prep:.0f}s | 복원천장 {ceil:.1f}% ===")
            m,tr=train_rf(Zw,y,lam,seed=a.seed)
            torch.cuda.synchronize(); t0=time.time()
            zs=[];ys=[]
            for d in range(10):
                yy=torch.full((100,),d,device=dev,dtype=torch.long)
                zs.append(sample(m,yy,k)); ys.append(np.full(100,d))
            with torch.no_grad():
                im=torch.cat([dec(z) for z in zs]).cpu().numpy()
            torch.cuda.synchronize(); gen=(time.time()-t0)/1000*1000
            acc=float((cls(im)==np.concatenate(ys)).mean()*100)
            rows.append(dict(dataset=a.dataset,seed=a.seed,reducer=red,k=k,lam=lam,천장=ceil,정확도=acc,
                             학습s=round(tr,1),생성s_per1000=round(gen,3),준비s=round(prep,1)))
            log(f"  λ={lam:g}  정확도 {acc:5.1f}%  학습 {tr:5.0f}s  생성 {gen:.3f}s/1000")
            pd.DataFrame(rows).to_csv(out,index=False,encoding="utf-8-sig")
            del m; torch.cuda.empty_cache()
    d=pd.DataFrame(rows); pd.set_option('display.width',200)
    print("\n"+"="*96); print(f"[{a.dataset}] 축소법 × 차원 (RF, {MAX_STEPS} step)"); print("="*96)
    print(d.round(3).to_string(index=False))
    print(f"\n저장: {out}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--dataset",choices=["mnist","fashion"],default="mnist")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--only",type=str,default="",help='예: "ae:32" 또는 "ae:32,pca:32"')
    main(ap.parse_args())
