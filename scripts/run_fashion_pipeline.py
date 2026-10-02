#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fashion-MNIST 잠재 파이프라인 구축 — MNIST 와 동일 절차를 그대로 복제한다.

왜
--
국소 평균 닫힘 측정에서 Fashion 은 유지율 84.3% 로 MNIST(96.1%) 쪽에 가깝고
CIFAR(16.6%) 와는 멀었다. 그래서 **검증 전에 예측을 박아두었다**:

    Fashion 의 UMAP 잠재 생성은 작동한다. 단 MNIST 보다 나쁘고,
    디코더 때문에 정확도 천장이 77~84% 근처에 형성된다 (MNIST 는 95%).

이 스크립트는 그 예측을 검증할 인프라를 만든다. 절차·하이퍼파라미터는
MNIST 와 한 글자도 바꾸지 않는다 — 바꾸면 비교가 성립하지 않는다.

  1) UMAP fit (60k, n_neighbors=15 min_dist=0.1 euclidean)
  2) 디코더 학습쌍 생성 (inverse_transform, 멀티프로세스)
     - 샘플링 구성은 MNIST 와 동일: near 45% / interp 35% / uniform 20%
  3) 디코더 학습 (MSE + 분류기 KL, w_kl=0.05)

  python3 run_fashion_pipeline.py --target 66000 --workers 8
"""
import argparse, glob, math, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/ 상위 = 프로젝트 루트
SAVE=f"{ROOT}/saved_models"; DATA=f"{ROOT}/data"
PAIR=f"{ROOT}/eval_cache/fashion_decoder_pairs"; os.makedirs(PAIR,exist_ok=True)
UMAP_P=f"{SAVE}/umap_model_fashion.joblib"
MIX_NEAR,MIX_INTERP=0.45,0.35                    # MNIST 와 동일
def log(m): print(m,flush=True)

# ---------------------------------------------------------------- 1) UMAP
def fit_umap():
    zp=f"{SAVE}/Z_train_fashion.npy"
    if os.path.exists(zp) and os.path.exists(UMAP_P):
        return (np.load(zp), np.load(f"{SAVE}/y_train_fashion.npy"),
                np.load(f"{SAVE}/z_mu_fashion.npy"), np.load(f"{SAVE}/z_std_fashion.npy"))
    import joblib, umap
    from torchvision import datasets
    ds=datasets.FashionMNIST(DATA,train=True,download=True)
    X=ds.data.numpy().reshape(len(ds.data),-1).astype(np.float32)/255.0
    y=np.array(ds.targets)
    log(f"[UMAP] fit  X={X.shape} ...")
    t0=time.time()
    um=umap.UMAP(n_components=2,n_neighbors=15,min_dist=0.1,metric="euclidean",random_state=42)
    Z=um.fit_transform(X)
    log(f"[UMAP] 완료 {time.time()-t0:.0f}s")
    mu=Z.mean(0,keepdims=True); sd=Z.std(0,keepdims=True)+1e-6
    joblib.dump(um,UMAP_P)
    np.save(zp,Z); np.save(f"{SAVE}/y_train_fashion.npy",y)
    np.save(f"{SAVE}/z_mu_fashion.npy",mu); np.save(f"{SAVE}/z_std_fashion.npy",sd)
    np.save(f"{SAVE}/X_train_fashion.npy",X)
    return Z,y,mu,sd

# ---------------------------------------------------------------- 2) 학습쌍
_um=_Z=_cen=_lo=_hi=_sd=None
def _init():
    global _um,_Z,_cen,_lo,_hi,_sd
    import joblib, umap  # noqa
    _um=joblib.load(UMAP_P); _Z=np.load(f"{SAVE}/Z_train_fashion.npy")
    y=np.load(f"{SAVE}/y_train_fashion.npy")
    _cen=np.stack([_Z[y==d].mean(0) for d in range(10)])
    _lo,_hi,_sd=_Z.min(0),_Z.max(0),_Z.std(0)

def _sample(n,rng):
    nn_=int(n*MIX_NEAR); ni=int(n*MIX_INTERP); nu=n-nn_-ni
    near=_Z[rng.choice(len(_Z),nn_,replace=True)]+rng.normal(0,_sd*0.05,(nn_,_Z.shape[1]))
    a,b=rng.integers(0,10,ni),rng.integers(0,10,ni); t=rng.uniform(-0.15,1.15,(ni,1))
    interp=_cen[a]*(1-t)+_cen[b]*t+rng.normal(0,_sd*0.10,(ni,_Z.shape[1]))
    pad=(_hi-_lo)*0.10
    unif=rng.uniform(_lo-pad,_hi+pad,(nu,_Z.shape[1]))
    out=np.concatenate([near,interp,unif]); rng.shuffle(out)
    return out.astype(np.float32)

def _task(job):
    tag,n,seed=job
    op=f"{PAIR}/pchunk_{tag:05d}.npz"
    if os.path.exists(op): return tag,n,0.0,True
    rng=np.random.default_rng(seed); z=_sample(n,rng)
    t0=time.time(); x=np.clip(_um.inverse_transform(z),0,1).astype(np.float32)
    np.savez_compressed(op+".tmp.npz",z=z,x=x); os.replace(op+".tmp.npz",op)
    return tag,n,time.time()-t0,False

def have():
    n=0
    for f in glob.glob(f"{PAIR}/*.npz"):
        with np.load(f) as d: n+=len(d["z"])
    return n

def gen_pairs(target,workers,chunk=1000):
    cur=have(); log(f"[PAIR] 보유 {cur} / 목표 {target}")
    if cur>=target: return
    need=target-cur; jobs=[(i,chunk,1234+i) for i in range(math.ceil(need/chunk))]
    t0=time.time(); done=0
    with ProcessPoolExecutor(max_workers=workers,initializer=_init) as ex:
        fu=[ex.submit(_task,j) for j in jobs]
        for k,f in enumerate(as_completed(fu),1):
            tag,n,dt,sk=f.result(); done+=n
            if k%5==0 or k==len(fu):
                el=time.time()-t0
                log(f"  [{k}/{len(fu)}] 누적 {cur+done}  {done/max(el,1e-9):.1f}/s  "
                    f"남은 {(len(fu)-k)*el/max(k,1)/60:.0f}분")
    log(f"[PAIR] 완료 {have()}쌍 / {(time.time()-t0)/60:.1f}분")

# ---------------------------------------------------------------- 3) 디코더
class FF(nn.Module):
    def __init__(s,ind=2,nf=128,sc=8.0):
        super().__init__(); s.register_buffer("B",torch.randn(ind,nf)*sc)
    def forward(s,z):
        p=2*math.pi*z@s.B; return torch.cat([torch.sin(p),torch.cos(p)],-1)

class Dec(nn.Module):
    def __init__(s,hidden=1024,layers=4):
        super().__init__(); s.ff=FF()
        l=[nn.Linear(256,hidden),nn.SiLU()]
        for _ in range(layers-1): l+=[nn.Linear(hidden,hidden),nn.SiLU()]
        l+=[nn.Linear(hidden,784)]; s.net=nn.Sequential(*l)
    def forward(s,z): return torch.sigmoid(s.net(s.ff(z)))

class SmallCNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.net=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(128*7*7,256),nn.ReLU(),nn.Linear(256,10))
    def forward(s,x): return s.net(x)

def train_decoder(w_kl=0.05,steps=20000,bs=512):
    dev=torch.device("cuda")
    out=f"{SAVE}/FashionDecoder_wkl{w_kl}".replace(".","p")+".pt"
    if os.path.exists(out): log(f"[DEC] 이미 있음 {out}"); return out
    zs,xs=[],[]
    for f in sorted(glob.glob(f"{PAIR}/*.npz")):
        with np.load(f) as d: zs.append(d["z"]); xs.append(d["x"])
    Z=np.concatenate(zs); X=np.concatenate(xs)
    mu,sd=np.load(f"{SAVE}/z_mu_fashion.npy"),np.load(f"{SAVE}/z_std_fashion.npy")
    Zw=torch.tensor((Z-mu)/sd,dtype=torch.float32)
    X=torch.tensor(X,dtype=torch.float32)
    log(f"[DEC] 학습쌍 {len(Z)}")
    clf=SmallCNN().to(dev); clf.load_state_dict(torch.load(f"{SAVE}/clf_fashion.pt",map_location=dev))
    clf.eval(); [p.requires_grad_(False) for p in clf.parameters()]
    with torch.no_grad():                                   # 교사 판정 사전계산
        P=torch.cat([torch.softmax(clf(X[i:i+1024].to(dev).view(-1,1,28,28)),1).cpu()
                     for i in range(0,len(X),1024)])
    d=Dec().to(dev); opt=torch.optim.AdamW(d.parameters(),lr=2e-4,weight_decay=1e-4)
    n=len(Z); ntr=n-3000; t0=time.time()
    for s in range(steps):
        i=torch.randint(0,ntr,(bs,))
        zb,xb,pb=Zw[i].to(dev),X[i].to(dev),P[i].to(dev)
        xh=d(zb); l=F.mse_loss(xh,xb)
        if w_kl>0:
            logp=torch.log_softmax(clf(xh.view(-1,1,28,28)),1)
            l=l+w_kl*F.kl_div(logp,pb,reduction="batchmean")
        opt.zero_grad(set_to_none=True); l.backward(); opt.step()
    with torch.no_grad():
        vm=F.mse_loss(d(Zw[ntr:].to(dev)),X[ntr:].to(dev)).item()
    torch.save(d.state_dict(),out)
    log(f"[DEC] 완료 {time.time()-t0:.0f}s  val MSE {vm:.5f}  → {out}")
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--target",type=int,default=66000)
    ap.add_argument("--workers",type=int,default=8)
    a=ap.parse_args()
    fit_umap(); gen_pairs(a.target,a.workers); train_decoder()
    log("\n=== Fashion 잠재 인프라 구축 완료 ===")
