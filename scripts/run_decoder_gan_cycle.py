#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""디코더 천장 올리기 #3 — MSE + 국소 판별손실 + cycle 손실.

왜 이 설계인가
--------------
디코더는 z→이미지 결정론적 MSE 회귀라 최적해가 E[x|z] 즉 국소 평균이다(실측 확인).
그런데 **평균을 없애면 오히려 나빠진다** — 검색 디코더(k=1)로 실험한 결과
MNIST 99.0→96.9%, Fashion 73.6→65.7% 로 악화했다. 생성된 z 는 학습데이터가 없는
빈 공간에 떨어지는데, 평균은 '그 위치에 맞는 타협안' 을 만들지만 검색은
엉뚱한 실제 이미지 한 장을 가져오기 때문이다.

그래서 **MSE 를 없애지 않고 유지**하되(빈 공간 안정성 보존), 선명도 목적만 따로 더한다.

    L = L_MSE + α·L_GAN(국소 판별) + β·L_cycle

  · 국소 판별기는 (z, 이미지) **쌍**을 본다. 진짜 쌍 (z,x), 가짜 쌍 (z,D(z)),
    그리고 **어긋난 쌍** (z, x⁻) 를 함께 학습시켜 "그럴듯하지만 위치가 틀린" 출력을 억제한다.
  · cycle 은 생성 이미지를 다시 잠재로 되돌려 원래 z 와 맞는지 본다.
    라벨을 전혀 쓰지 않으므로 조건부 디코더 같은 부정행위 경로가 없다.

★ umap.transform 은 numba 단일코어라 학습 중 쓸 수 없다(3000장 2.2초).
  그래서 이미지→z 를 근사하는 **빠른 인코더**를 먼저 학습해 cycle 에 쓴다.

평가 (정확도만 보면 안 됨)
  1) 생성 z 정확도  2) z 무력화 3종  3) cycle 오차  4) **밀도 구간별 정확도**
  4번이 중단 판정 기준이다 — 저밀도 구간이 개선되지 않으면 평균화 문제가 아니라
  2D 표현 자체의 정보 손실이므로 디코더 개선의 여지가 제한적이다.

  python3 run_decoder_gan_cycle.py --alpha 0.02 --beta 1.0
"""
import argparse, time, sys, os
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
sys.argv=[sys.argv[0]]+sys.argv[1:]
import run_baseline_vs_umap as B, run_fashion_pipeline as FP
SAVE, RESULT, dev = B.SAVE, B.RESULT, B.device
def log(m): print(m, flush=True)

# ─────────────────────────────── 자원
X=np.load(f"{SAVE}/X_train_fashion.npy"); y=np.load(f"{SAVE}/y_train_fashion.npy")
Z=np.load(f"{SAVE}/Z_train_fashion.npy")
mu,sd=np.load(f"{SAVE}/z_mu_fashion.npy"),np.load(f"{SAVE}/z_std_fashion.npy")
Zw=torch.tensor((Z-mu)/sd,dtype=torch.float32); Xt=torch.tensor(X,dtype=torch.float32)
clf=FP.SmallCNN().to(dev); clf.load_state_dict(torch.load(f"{SAVE}/clf_fashion.pt",map_location=dev))
clf.eval(); [p.requires_grad_(False) for p in clf.parameters()]
def cls(im):
    with torch.no_grad():
        return torch.cat([clf(torch.as_tensor(im[i:i+512]).to(dev).view(-1,1,28,28)).argmax(1).cpu()
                          for i in range(0,len(im),512)]).numpy()

# ─────────────────────────────── 빠른 인코더 (cycle 용)
class Enc(nn.Module):
    def __init__(s):
        super().__init__()
        s.net=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.SiLU(),nn.MaxPool2d(2),
                            nn.Conv2d(32,64,3,padding=1),nn.SiLU(),nn.MaxPool2d(2),
                            nn.Flatten(),nn.Linear(64*7*7,256),nn.SiLU(),nn.Linear(256,2))
    def forward(s,x): return s.net(x.view(-1,1,28,28))

def get_encoder():
    p=f"{SAVE}/FashionEncoder_cycle.pt"
    e=Enc().to(dev)
    if os.path.exists(p):
        e.load_state_dict(torch.load(p,map_location=dev)); e.eval(); return e
    opt=torch.optim.AdamW(e.parameters(),lr=1e-3,weight_decay=1e-4); t0=time.time()
    n=len(Xt)-5000
    for s in range(8000):
        i=torch.randint(0,n,(256,))
        l=F.mse_loss(e(Xt[i].to(dev)),Zw[i].to(dev))
        opt.zero_grad(set_to_none=True); l.backward(); opt.step()
    e.eval()
    with torch.no_grad():
        v=F.mse_loss(e(Xt[n:].to(dev)),Zw[n:].to(dev)).item()
    torch.save(e.state_dict(),p)
    log(f"[Enc] 학습 {time.time()-t0:.0f}s  val MSE {v:.5f}  (z 분산 1.0 대비)")
    return e

# ─────────────────────────────── 국소 판별기 (z, 이미지) 쌍
class Disc(nn.Module):
    def __init__(s,w=64):
        super().__init__()
        s.zf=nn.Linear(2,w)
        s.c=nn.Sequential(nn.Conv2d(1,w,4,2,1),nn.SiLU(),      # 14
                          nn.Conv2d(w,w*2,4,2,1),nn.SiLU(),    # 7
                          nn.Conv2d(w*2,w*2,3,1,1),nn.SiLU())
        s.head=nn.Sequential(nn.Linear(w*2*7*7+w,256),nn.SiLU(),nn.Linear(256,1))
    def forward(s,x,z):
        h=s.c(x.view(-1,1,28,28)).flatten(1)
        return s.head(torch.cat([h,s.zf(z)],-1)).squeeze(1)

# ─────────────────────────────── 학습
def train(alpha,beta,steps,bs=256):
    dec=FP.Dec().to(dev)
    dec.load_state_dict(torch.load(f"{SAVE}/FashionDecoder_wkl0p05.pt",map_location=dev))  # 기존에서 출발
    enc=get_encoder(); [p.requires_grad_(False) for p in enc.parameters()]
    D=Disc().to(dev)
    og=torch.optim.AdamW(dec.parameters(),lr=1e-4,weight_decay=1e-4)
    od=torch.optim.AdamW(D.parameters(),lr=2e-4,betas=(0.5,0.9))
    n=len(Zw); t0=time.time()
    for s in range(steps):
        i=torch.randint(0,n,(bs,)); j=torch.randint(0,n,(bs,))     # j = 어긋난 쌍용
        zb,xb,xm=Zw[i].to(dev),Xt[i].to(dev),Xt[j].to(dev)
        # ---- 판별기: 진짜(z,x)=1 / 가짜(z,D(z))=0 / 어긋남(z,x⁻)=0
        with torch.no_grad(): fake=dec(zb)
        ld=(F.binary_cross_entropy_with_logits(D(xb,zb),torch.ones(bs,device=dev))
           +F.binary_cross_entropy_with_logits(D(fake,zb),torch.zeros(bs,device=dev))
           +F.binary_cross_entropy_with_logits(D(xm,zb),torch.zeros(bs,device=dev)))/3
        od.zero_grad(set_to_none=True); ld.backward(); od.step()
        # ---- 디코더: MSE + α·GAN + β·cycle
        xh=dec(zb)
        l_mse=F.mse_loss(xh,xb)
        l_gan=F.binary_cross_entropy_with_logits(D(xh,zb),torch.ones(bs,device=dev))
        l_cyc=F.mse_loss(enc(xh),zb)
        l=l_mse+alpha*l_gan+beta*l_cyc
        og.zero_grad(set_to_none=True); l.backward(); og.step()
    dec.eval()
    log(f"[Dec] fine-tune {time.time()-t0:.0f}s  (MSE {l_mse.item():.5f} GAN {l_gan.item():.3f} cyc {l_cyc.item():.5f})")
    return dec, enc

# ─────────────────────────────── 평가
def evaluate(dec, enc, tag, gen, Zg, yg, dens):
    def render(Zq):
        with torch.no_grad():
            return torch.cat([dec(torch.tensor(Zq[i:i+512]).to(dev)).cpu() for i in range(0,len(Zq),512)]).numpy()
    im=render(Zg); acc=float((cls(im)==yg).mean()*100)
    with torch.no_grad():
        cyc=float(F.mse_loss(enc(torch.tensor(im).to(dev)),torch.tensor(Zg).to(dev)).item())
    rng=np.random.default_rng(0)
    a_sh=float((cls(render(Zg[rng.permutation(len(Zg))]))==yg).mean()*100)
    cen=np.stack([Zw.numpy()[y==c].mean(0) for c in range(10)])
    a_ct=float((cls(render(cen[yg]))==yg).mean()*100)
    a_rd=float((cls(render(rng.normal(size=Zg.shape).astype(np.float32)))==yg).mean()*100)
    # 밀도 구간별
    q=np.quantile(dens,[0.25,0.5,0.75])
    bins=np.digitize(dens,q); pr=cls(im)
    dacc=[float((pr[bins==b]==yg[bins==b]).mean()*100) for b in range(4)]
    return dict(tag=tag, 정확도=acc, z섞기=a_sh, z중심상수=a_ct, z무작위=a_rd,
                cycle오차=cyc, 저밀도=dacc[0], 중저=dacc[1], 중고=dacc[2], 고밀도=dacc[3])

def main(a):
    # 생성 latent (RF λ=6, 20k step)
    import run_retrieval_decoder as RD
    gen=RD.get_generator("fashion",Zw.numpy(),y,None)
    with torch.no_grad():
        Zg=[];yg=[]
        for d in range(10):
            yy=torch.full((300,),d,device=dev,dtype=torch.long)
            Zg.append(B.rf_latent(gen,yy).cpu()); yg.append(np.full(300,d))
        Zg=torch.cat(Zg).numpy(); yg=np.concatenate(yg)
    # 생성 z 의 학습셋 밀도 (k=10 NN 평균거리의 역수)
    nn_=NearestNeighbors(n_neighbors=10).fit(Zw.numpy())
    dist,_=nn_.kneighbors(Zg); dens=1.0/(dist.mean(1)+1e-9)

    rows=[]
    base=FP.Dec().to(dev); base.load_state_dict(torch.load(f"{SAVE}/FashionDecoder_wkl0p05.pt",map_location=dev)); base.eval()
    enc0=get_encoder()
    rows.append(evaluate(base,enc0,"기존 (MSE+KL)",gen,Zg,yg,dens))
    for al,be in [(a.alpha,0.0),(0.0,a.beta),(a.alpha,a.beta)]:
        dec,enc=train(al,be,a.steps)
        rows.append(evaluate(dec,enc,f"α={al:g} β={be:g}",gen,Zg,yg,dens))
        del dec; torch.cuda.empty_cache()
    d=pd.DataFrame(rows)
    pd.set_option('display.width',220)
    print("\n"+"="*110); print("Fashion 디코더 — MSE + 국소판별 + cycle"); print("="*110)
    print(d.round(3).to_string(index=False))
    b=d.iloc[0]
    print(f"\n  기존 대비 최고 개선: {d.정확도.max()-b.정확도:+.2f}%p")
    print(f"  z 무력화 통과 여부 (셋 다 정확도가 크게 떨어져야 함):")
    for _,r in d.iterrows():
        ok = all(r[k] < r.정확도-10 for k in ("z섞기","z중심상수","z무작위"))
        print(f"    {r.tag:16s} 섞기 {r.z섞기:5.1f} 중심 {r.z중심상수:5.1f} 무작위 {r.z무작위:5.1f}  → {'통과' if ok else '★미통과'}")
    print(f"\n  밀도 구간별 (저→고):")
    for _,r in d.iterrows():
        print(f"    {r.tag:16s} {r.저밀도:5.1f} {r.중저:5.1f} {r.중고:5.1f} {r.고밀도:5.1f}")
    print("\n  ※ 저밀도 구간이 개선되지 않으면 평균화가 아니라 2D 표현의 정보손실이 원인이다.")
    f=f"{RESULT}/decoder_gan_cycle.csv"; d.to_csv(f,index=False,encoding="utf-8-sig"); print(f"\n저장: {f}")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--alpha",type=float,default=0.02); ap.add_argument("--beta",type=float,default=1.0)
    ap.add_argument("--steps",type=int,default=8000)
    main(ap.parse_args())
