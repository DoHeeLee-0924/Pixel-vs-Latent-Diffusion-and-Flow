#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""검색 기반 디코더 — '국소 평균' 을 완전히 제거하면 천장이 어디까지 오르는가.

배경
----
현재 디코더는 z → 이미지 결정론적 MSE 회귀라, 최적해가 E[x|z] 즉 **국소 평균**이다.
실측으로 확인됨: 디코더 출력은 원본보다 '이웃 32개 평균' 에 5.9배(MNIST)/4.2배(Fashion) 가깝다.
그래서 복원 천장이 생긴다 (MNIST 92.4% / Fashion 66.3% / CIFAR 13.3%).

이 스크립트는 **평균을 아예 안 내는** 디코더를 만들어 상한선을 잰다.
    z → 가장 가까운 학습 latent 를 찾아 → 그 실제 이미지를 그대로 반환

이건 생성 novelty 가 없으므로 실용 방법이 아니라 **기준선**이다.
"평균 제거만으로 천장이 얼마나 오르는가" 를 알면, M-head/GAN 같은
진짜 해법이 목표로 삼을 값이 정해진다.

같이 재는 것
    · z 무력화 3종 (섞기 / 클래스중심 상수 / 무작위) — 통과 못 하면 의미 없음
    · 중복률 — 같은 학습 이미지를 몇 번 반복해 내놓는가 (암기 위험)
    · 속도

  python3 run_retrieval_decoder.py --dataset mnist
"""
import argparse, time, sys
import numpy as np, pandas as pd, torch
from sklearn.neighbors import NearestNeighbors
sys.argv=[sys.argv[0]]+sys.argv[1:]

import run_baseline_vs_umap as B
SAVE=B.SAVE; dev=B.device
RESULT=B.RESULT

def load(ds):
    if ds=="mnist":
        from torchvision import datasets
        d=datasets.MNIST(f"{B.ROOT}/data",train=True,download=True)
        X=d.data.numpy().reshape(-1,784).astype(np.float32)/255.0
        Z=np.load(f"{SAVE}/Z_train.npy"); y=np.load(f"{SAVE}/y_train.npy")
        mu,sd=np.load(f"{SAVE}/z_mu.npy"),np.load(f"{SAVE}/z_std.npy")
        dec=B.UMAPDecoder().to(dev); dec.load_state_dict(torch.load(f"{SAVE}/UMAPDecoder_v2_kl_wkl0p05.pt",map_location=dev))
        def cls(im):
            with torch.no_grad():
                return torch.cat([torch.softmax(B.clf(torch.as_tensor(im[i:i+512]).to(dev).view(-1,1,28,28)),1)[:,:10].argmax(1).cpu()
                                  for i in range(0,len(im),512)]).numpy()
        ck=f"{SAVE}/bvu_latent_cg6_rf.pt"
    else:
        import run_fashion_pipeline as FP
        X=np.load(f"{SAVE}/X_train_fashion.npy")
        Z=np.load(f"{SAVE}/Z_train_fashion.npy"); y=np.load(f"{SAVE}/y_train_fashion.npy")
        mu,sd=np.load(f"{SAVE}/z_mu_fashion.npy"),np.load(f"{SAVE}/z_std_fashion.npy")
        dec=FP.Dec().to(dev); dec.load_state_dict(torch.load(f"{SAVE}/FashionDecoder_wkl0p05.pt",map_location=dev))
        clf_=FP.SmallCNN().to(dev); clf_.load_state_dict(torch.load(f"{SAVE}/clf_fashion.pt",map_location=dev)); clf_.eval()
        def cls(im):
            with torch.no_grad():
                return torch.cat([clf_(torch.as_tensor(im[i:i+512]).to(dev).view(-1,1,28,28)).argmax(1).cpu()
                                  for i in range(0,len(im),512)]).numpy()
        ck=None
    dec.eval()
    return X,((Z-mu)/sd).astype(np.float32),y,dec,cls,ck

def get_generator(ds, Zw, y, ck):
    """생성 latent 를 만들 RF λ=6. MNIST 는 저장본, Fashion 은 빠르게 학습."""
    import torch.nn.functional as F
    m=B.CondMLP().to(dev)
    if ck and __import__("os").path.exists(ck):
        m.load_state_dict(torch.load(ck,map_location=dev)); m.eval(); return m
    cs=[];rs=[]
    for d in range(10):
        p=Zw[y==d]; c=p.mean(0); cs.append(c); rs.append(float(np.quantile(np.linalg.norm(p-c,axis=1),0.9)))
    ct=torch.tensor(np.stack(cs),dtype=torch.float32,device=dev); rt=torch.tensor(np.array(rs),dtype=torch.float32,device=dev)
    Zt=torch.tensor(Zw); Yt=torch.tensor(y,dtype=torch.long)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4); MS=20000
    torch.manual_seed(0)
    for s in range(MS):
        i=torch.randint(0,len(Zt),(256,)); x=Zt[i].to(dev); yy=Yt[i].to(dev)
        x0=torch.randn_like(x); tt=torch.rand(256,device=dev); tv=tt.view(-1,1)
        xr=(1-tv)*x0+tv*x; vh=m(xr,tt,yy); l=F.mse_loss(vh,x-x0)
        lam=B.center_lambda_schedule(s+1,MS,6.0)
        if lam>0: l=l+lam*B.center_guidance_loss(xr+(1-tv)*vh,yy,ct,rt)
        opt.zero_grad(set_to_none=True); l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    m.eval(); return m

def main(a):
    X,Zw,y,dec,cls,ck=load(a.dataset)
    rng=np.random.default_rng(0)
    # 검색 DB = 실제 학습쌍 (z, 이미지)
    idx=NearestNeighbors(n_neighbors=1).fit(Zw)
    gen=get_generator(a.dataset,Zw,y,ck)
    N=500
    with torch.no_grad():
        Zg=[];yg=[]
        for d in range(10):
            yy=torch.full((N,),d,device=dev,dtype=torch.long)
            Zg.append(B.rf_latent(gen,yy).cpu()); yg.append(np.full(N,d))
        Zg=torch.cat(Zg).numpy(); yg=np.concatenate(yg)

    def retrieve(Zq):
        _,i=idx.kneighbors(Zq); i=i[:,0]
        return X[i], i
    def mlp(Zq):
        with torch.no_grad():
            return torch.cat([dec(torch.tensor(Zq[i:i+512]).to(dev)).cpu() for i in range(0,len(Zq),512)]).numpy()

    rows=[]
    def ev(name, imgs, ids=None, sec=None):
        acc=float((cls(imgs)==yg).mean()*100)
        dup=(1-len(np.unique(ids))/len(ids))*100 if ids is not None else np.nan
        rows.append(dict(방식=name, 정확도=acc, 중복률=dup,
                         s_per1000=(sec/len(Zg)*1000 if sec else np.nan)))
        return acc

    # ── 기준: 현재 MLP 디코더
    t0=time.time(); im=mlp(Zg); t_mlp=time.time()-t0
    ev("현재 MLP 디코더", im, None, t_mlp)
    # ── 검색 디코더
    t0=time.time(); im,ids=retrieve(Zg); t_ret=time.time()-t0
    ev("검색 (k=1)", im, ids, t_ret)

    # ── z 무력화 3종 (검색 디코더 기준)
    perm=rng.permutation(len(Zg))
    im,ids=retrieve(Zg[perm]); ev("  ↳ z 섞기", im, ids)
    cen=np.stack([Zw[y==c].mean(0) for c in range(10)])
    im,ids=retrieve(cen[yg]);  ev("  ↳ z = 클래스중심 상수", im, ids)
    im,ids=retrieve(rng.normal(size=Zg.shape).astype(np.float32)); ev("  ↳ z = 무작위 N(0,1)", im, ids)

    d=pd.DataFrame(rows)
    print("="*74); print(f"[{a.dataset.upper()}] 검색 디코더 vs 현재 MLP 디코더 (생성 latent {len(Zg)}개)"); print("="*74)
    print(d.round(3).to_string(index=False))
    base=d.iloc[0].정확도; ret=d.iloc[1].정확도
    print(f"\n  천장 상승: {base:.1f}% → {ret:.1f}%  ({ret-base:+.1f}%p)")
    print(f"  속도: MLP {d.iloc[0].s_per1000:.3f} → 검색 {d.iloc[1].s_per1000:.3f} s/1000")
    print(f"  중복률 {d.iloc[1].중복률:.1f}%  (같은 학습이미지를 반복 반환하는 비율)")
    ok=all(d.iloc[i].정확도 < ret-10 for i in (2,3,4))
    print(f"\n  z 무력화 3종: {'통과 (z 가 실제로 쓰임)' if ok else '★ 미통과 — z 없이도 정확도 유지'}")
    d.insert(0,"dataset",a.dataset)
    f=f"{RESULT}/retrieval_decoder_{a.dataset}.csv"
    d.to_csv(f,index=False,encoding="utf-8-sig"); print(f"\n저장: {f}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--dataset",choices=["mnist","fashion"],default="mnist")
    main(ap.parse_args())
