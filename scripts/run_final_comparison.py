#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""종합 비교 — 픽셀 baseline vs UMAP vs PCA vs AE.

모든 방법을 **동일 조건(같은 step, 같은 시드, 같은 분류기)** 으로 돌려
학습시간 / 생성시간 / 전체정확도 / 클래스별 정확도 / 복원천장 을 한 표에 모은다.

기존 결과들은 방법마다 step·시드가 달라 직접 비교가 어려웠다. 여기서 통일한다.

  python3 run_final_comparison.py --dataset mnist
"""
import argparse, os, time, math, sys
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
sys.argv=[sys.argv[0]]+sys.argv[1:]
import run_baseline_vs_umap as B
import run_reducer_sweep as RS          # get_latent / MLP / train_rf / sample 재사용
SAVE,RESULT,dev = B.SAVE,B.RESULT,B.device
STEPS=int(os.environ.get("STEPS",50000)); SEED=int(os.environ.get("SEED",0))
SAMPDIR=f"{B.ROOT}/eval_cache/samples"; os.makedirs(SAMPDIR,exist_ok=True)
# 시드 반복처럼 일부 조건만 돌릴 때 쓴다. 예: ONLY="pixel,ae,ae_ddpm"
ONLY=set(filter(None,os.environ.get("ONLY","").split(",")))
def want(name): return (not ONLY) or (name in ONLY)
N_EVAL=int(os.environ.get("N_EVAL",200))
def log(m): print(m,flush=True)

def main(a):
    X,y,cls = RS.load(a.dataset)
    out=f"{RESULT}/final_comparison_{a.dataset}_seed{SEED}.csv"
    rows = pd.read_csv(out,encoding="utf-8-sig").to_dict("records") if os.path.exists(out) else []
    done={(r["method"],r["k"],r["lam"]) for r in rows}

    def record(method,k,lam,ceil,imgs,ys,train_s,gen_s,prep_s):
        # 시각화용: 클래스당 8장 (그림 그릴 때 씀)
        sel=np.concatenate([np.where(ys==c)[0][:8] for c in range(10)])
        np.save(f"{SAMPDIR}/{a.dataset}_{method}_k{k}_lam{lam:g}_seed{SEED}.npy",
                imgs[sel].astype(np.float32))
        # 다양성 측정용: 생성한 것 전부 (클래스당 N_EVAL장). 80장으로는 다양성을 못 잰다.
        np.savez_compressed(f"{SAMPDIR}/full_{a.dataset}_{method}_k{k}_lam{lam:g}_seed{SEED}.npz",
                            imgs=imgs.astype(np.float16), ys=ys.astype(np.int16))
        pr=cls(imgs); acc=float((pr==ys).mean()*100)
        per={f"c{c}": float((pr[ys==c]==c).mean()*100) for c in range(10)}
        rows.append(dict(dataset=a.dataset,seed=SEED,method=method,k=k,lam=lam,
                         천장=ceil,정확도=acc,학습s=round(train_s,1),
                         생성s_per1000=round(gen_s,3),준비s=round(prep_s,1),**per))
        log(f"  {method:10s} k={k:<5} λ={lam:g}  정확도 {acc:5.2f}%  학습 {train_s:6.1f}s  생성 {gen_s:.3f}s/1000")
        pd.DataFrame(rows).to_csv(out,index=False,encoding="utf-8-sig")

    # ── 픽셀 baseline — DDPM 과 RF 둘 다 (베이스라인을 약하게 잡지 않기 위해)
    #
    # 잠재 쪽은 RF 를 쓰는데 픽셀만 DDPM 으로 두면 "공간"과 "생성기" 두 변수가
    # 한꺼번에 바뀐다. 3시드 실측에서 생성기 효과가 공간과 강하게 상호작용했다:
    #   MNIST  픽셀 DDPM 98.57 / RF 96.50   잠재 DDPM 88.43 / RF 98.27
    #   Fashion 픽셀 DDPM 87.37 / RF 89.53  잠재 DDPM 72.20 / RF 77.13
    # 즉 Fashion 픽셀의 최선은 RF 인데 DDPM 만 재면 베이스라인을 낮춰 잡는 셈이다.
    # 둘 다 재고 **더 높은 쪽**을 픽셀 대표로 삼는다.
    for pname, gen_kind in (("pixel", "ddpm"), ("pixel_rf", "rf")):
        if not want(pname): continue
        if (pname,0,0.0) in done: log(f"  [SKIP] {pname}"); continue
        from torchvision import datasets, transforms
        ds=(datasets.MNIST if a.dataset=="mnist" else datasets.FashionMNIST)(
            f"{B.ROOT}/data",train=True,download=True,transform=transforms.ToTensor())
        dl=DataLoader(ds,batch_size=B.BATCH,shuffle=True,num_workers=4,pin_memory=True,drop_last=True)
        torch.manual_seed(SEED)
        m=B.CondUNet().to(dev); ema=B.EMA(m,0.999)
        opt=torch.optim.AdamW(m.parameters(),lr=B.LR,weight_decay=1e-4)
        it=iter(dl); t0=time.time()
        for s_ in range(STEPS):
            try: xb,yb=next(it)
            except StopIteration: it=iter(dl); xb,yb=next(it)
            xb=(xb.to(dev)*2-1); yb=yb.to(dev)
            if gen_kind=="ddpm":
                ti=torch.randint(0,B.T,(xb.size(0),),device=dev); eps=torch.randn_like(xb)
                ab=B.abar[ti].view(-1,1,1,1)
                xt=torch.sqrt(ab)*xb+torch.sqrt(1-ab)*eps
                l=F.mse_loss(m(xt,ti.float()/(B.T-1),yb),eps)
            else:                                  # rectified flow — 잠재 쪽과 같은 목적함수
                x0=torch.randn_like(xb); tt=torch.rand(xb.size(0),device=dev)
                tv=tt.view(-1,1,1,1)
                xt=(1-tv)*x0+tv*xb
                l=F.mse_loss(m(xt,tt,yb),xb-x0)
            opt.zero_grad(set_to_none=True); l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); ema.update(m)
        tr=time.time()-t0
        em=B.CondUNet().to(dev); ema.copy_to(em); em.eval()
        sampler = B.ddim_pixel if gen_kind=="ddpm" else B.rf_pixel
        torch.cuda.synchronize(); t0=time.time(); ims=[];ys=[]
        for d in range(10):
            yy=torch.full((N_EVAL,),d,device=dev,dtype=torch.long)
            with torch.no_grad(): ims.append(((sampler(em,yy).clamp(-1,1)+1)/2).cpu())
            ys.append(np.full(N_EVAL,d))
        torch.cuda.synchronize(); gen=(time.time()-t0)/(N_EVAL*10)*1000
        record(pname,0,0.0,np.nan,torch.cat(ims).numpy().reshape(-1,784),np.concatenate(ys),tr,gen,0.0)
        del m,em; torch.cuda.empty_cache()

    # ── 잠재 3종 x 생성기 2종 (RF / DDPM)
    #    픽셀에도 두 생성기를 다 재므로 잠재에도 다 재야 격자가 완성된다.
    for red,k in [("umap",2),("pca",32),("ae",32)]:
        Zw=dec=None
        for gen_kind in ("rf","ddpm"):
          for lam in (0.0,6.0):
            name = red if gen_kind=="rf" else f"{red}_ddpm"
            if not want(name): continue
            if (name,k,lam) in done: log(f"  [SKIP] {name} λ={lam:g}"); continue
            if Zw is None:
                Zw,dec,prep=RS.get_latent(a.dataset,red,k,X,y)
                with torch.no_grad():
                    rc=torch.cat([dec(torch.tensor(Zw[i:i+512]).to(dev)).cpu() for i in range(0,20000,512)]).numpy()
                ceil=float((cls(rc)==y[:len(rc)]).mean()*100)
            if gen_kind=="rf": m,tr=RS.train_rf(Zw,y,lam,steps=STEPS,seed=SEED)
            else:              m,tr=RS.train_ddpm(Zw,y,lam,steps=STEPS,seed=SEED)
            sampler = RS.sample if gen_kind=="rf" else RS.sample_ddpm
            torch.cuda.synchronize(); t0=time.time(); ims=[];ys=[]
            for d in range(10):
                yy=torch.full((N_EVAL,),d,device=dev,dtype=torch.long)
                with torch.no_grad(): ims.append(dec(sampler(m,yy,k)).cpu())
                ys.append(np.full(N_EVAL,d))
            torch.cuda.synchronize(); gen=(time.time()-t0)/(N_EVAL*10)*1000
            record(name,k,lam,ceil,torch.cat(ims).numpy(),np.concatenate(ys),tr,gen,prep)
            del m; torch.cuda.empty_cache()

    d=pd.DataFrame(rows); pd.set_option('display.width',230)
    print("\n"+"="*104); print(f"[{a.dataset}] 종합 비교 (STEPS={STEPS}, seed={SEED})"); print("="*104)
    print(d[["method","k","lam","천장","정확도","학습s","생성s_per1000","준비s"]].round(2).to_string(index=False))
    print(f"\n저장: {out}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--dataset",choices=["mnist","fashion"],default="mnist")
    main(ap.parse_args())
