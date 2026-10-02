#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""② CIFAR-10 시간 대비 정확도 — 픽셀 diffusion vs AE 잠재 diffusion.

왜
--
이 프로젝트의 원래 주장은 "잠재공간이 **시간 대비 정확도**에서 유리하다" 였다.
MNIST 에서는 성립한다 (동등 정확도, 학습 6.5배·생성 19배 빠름).
CIFAR 로 확장되는지가 남았다.

UMAP 잠재로는 불가능하다 — 복원이 안 된다 (probe 16.7%, 상한 91.4%).
원인은 UMAP 이 가역 압축이 아니기 때문이고, 표현·차원·데이터량으로 안 고쳐졌다.

그래서 잠재를 **AE 로 바꾼다**. 복원이 설계상 보장되고, 이게 표준 latent diffusion
(Stable Diffusion) 방식이다. UMAP 을 AE 로 갈아끼우면 틀은 그대로다.

★ 잠재는 flat 벡터가 아니라 **공간 구조(8x8x4)** 로 둔다.
  앞선 ae_latent 실험은 UMAP 과 조건을 맞추려 flat 벡터를 썼고 복원 천장이
  74.6% 였다. 실제 latent diffusion 은 공간 잠재를 쓰며 같은 차원수에서
  복원이 훨씬 좋다. 복원 천장이 곧 잠재 경로의 정확도 천장이므로 중요하다.

공정성 규칙
    · 픽셀/잠재 모두 같은 UNet 계열, 같은 노이즈 스케줄, 같은 DDIM 스텝
    · 같은 분류기(ViT-SWAG + logreg)로 채점
    · AE 는 **1회성 인프라** — 한 번 학습해 모든 seed 가 공유하고 비용은 따로 보고
      (MNIST 에서 UMAP+디코더를 1회성으로 계산한 것과 같은 회계)
    · (step, 누적 학습시간, 정확도) 를 주기적으로 기록 → '정확도 도달 시간'

  python3 run_cifar_speed.py --which pixel  --seed 0
  python3 run_cifar_speed.py --which latent --seed 0
"""
import argparse, math, os, time
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms

ROOT="/home/ldh3122/SCLAB_2026FW"; DATA=f"{ROOT}/data"
RESULT=f"{ROOT}/experiment_results"; SAVE=f"{ROOT}/saved_models"; CACHE=f"{ROOT}/eval_cache/cifar_speed"
os.makedirs(CACHE,exist_ok=True)
dev=torch.device("cuda")

T_DIFF   = 1000              # 노이즈 스케줄 길이
DDIM     = 100               # 샘플링 스텝 (픽셀/잠재 공통)
BATCH    = int(os.environ.get("BATCH",128))
BASE     = int(os.environ.get("BASE",128))   # UNet 폭. 앞선 실패는 base 가 작았다
ATTN     = os.environ.get("ATTN","1")=="1"  # 16x16 에 self-attention
LR       = 2e-4
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 5000))
N_EVAL   = int(os.environ.get("N_EVAL", 100))     # 클래스당
# 잠재 용량. 복원 천장이 곧 잠재 경로의 정확도 천장이므로 충분히 커야 공정하다.
# (8x8x4=256, 12배 압축은 천장 53.5% 로 너무 낮았다)
AE_LAT_CH = int(os.environ.get("AE_CH", 4))
AE_LAT_HW = int(os.environ.get("AE_HW", 16))       # 16x16x4 = 1024, 3배 압축
AE_EPOCHS = int(os.environ.get("AE_EPOCHS", 40))
def log(m): print(m,flush=True)

# ----------------------------------------------------------------- 데이터
def cifar():
    ds=datasets.CIFAR10(DATA,train=True,download=True)
    x=np.asarray(ds.data).astype(np.float32).transpose(0,3,1,2)/255.0
    return x, np.array(ds.targets)

# ----------------------------------------------------------------- 채점기
class Probe:
    """복원·생성물 채점기. ViT-SWAG 특징 + 로지스틱. 픽셀/잠재 공통."""
    def __init__(self, x, y, n_fit=12000):
        w=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        self.net=models.vit_b_16(weights=w).to(dev).eval(); self.net.heads=nn.Identity()
        self.norm=transforms.Normalize(w.transforms().mean,w.transforms().std)
        f=f"{CACHE}/probe_feat_{n_fit}.npy"
        F_=np.load(f) if os.path.exists(f) else self.feats(torch.tensor(x[:n_fit]))
        if not os.path.exists(f): np.save(f,F_)
        self.lr=LogisticRegression(max_iter=2000,n_jobs=-1).fit(F_,y[:n_fit])
    @torch.no_grad()
    def feats(self,t):
        out=[]
        for i in range(0,len(t),200):
            xb=F.interpolate(t[i:i+200].to(dev),224,mode="bilinear",align_corners=False)
            out.append(self.net(self.norm(xb)).float().cpu().numpy())
        return np.concatenate(out)
    def __call__(self,t): return self.lr.predict(self.feats(t))

# ----------------------------------------------------------------- AE (1회성)
class AE(nn.Module):
    """32x32x3 <-> 8x8x4 공간 잠재."""
    def __init__(self, w=128):
        super().__init__()
        nd=int(round(math.log2(32/AE_LAT_HW)))          # 32->AE_LAT_HW 다운샘플 횟수
        e=[nn.Conv2d(3,w,3,1,1), nn.GroupNorm(8,w), nn.SiLU()]
        for _ in range(nd): e+=[nn.Conv2d(w,w,4,2,1), nn.GroupNorm(8,w), nn.SiLU()]
        e+=[nn.Conv2d(w,w,3,1,1), nn.GroupNorm(8,w), nn.SiLU(), nn.Conv2d(w,AE_LAT_CH,3,1,1)]
        self.enc=nn.Sequential(*e)
        d=[nn.Conv2d(AE_LAT_CH,w,3,1,1), nn.GroupNorm(8,w), nn.SiLU()]
        for _ in range(nd): d+=[nn.ConvTranspose2d(w,w,4,2,1), nn.GroupNorm(8,w), nn.SiLU()]
        d+=[nn.Conv2d(w,w,3,1,1), nn.GroupNorm(8,w), nn.SiLU(), nn.Conv2d(w,3,3,1,1)]
        self.dec=nn.Sequential(*d)
    def encode(self,x): return self.enc(x*2-1)
    def decode(self,z): return torch.sigmoid(self.dec(z))

def get_ae(x, epochs=None):
    """1회성 인프라. 학습 시간을 별도로 기록한다."""
    epochs = epochs or AE_EPOCHS
    p=f"{SAVE}/cifar_ae_{AE_LAT_CH}x{AE_LAT_HW}_v2.pt"; pm=f"{CACHE}/ae_meta_{AE_LAT_CH}x{AE_LAT_HW}.npz"
    m=AE().to(dev)
    if os.path.exists(p):
        m.load_state_dict(torch.load(p,map_location=dev)); m.eval()
        if os.path.exists(pm):
            d=np.load(pm)
            return m, float(d["sec"]), (torch.tensor(d["mu"]), torch.tensor(d["sd"]))
        # 메타만 없으면 재학습하지 않고 통계만 다시 잰다
        with torch.no_grad():
            z=torch.cat([m.encode(torch.tensor(x[i:i+256]).to(dev)).cpu() for i in range(0,8000,256)])
        mu=z.mean((0,2,3),keepdim=True); sd=z.std((0,2,3),keepdim=True)
        np.savez(pm,sec=0.0,mu=mu.numpy(),sd=sd.numpy())
        log("[AE] 체크포인트 재사용, 채널 통계 재계산")
        return m, 0.0, (mu,sd)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
    dl=DataLoader(TensorDataset(torch.tensor(x)),batch_size=256,shuffle=True,drop_last=True)
    t0=time.time()
    for ep in range(epochs):
        for (xb,) in dl:
            xb=xb.to(dev,non_blocking=True)
            loss=F.mse_loss(m.decode(m.encode(xb)),xb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    sec=time.time()-t0; m.eval()
    with torch.no_grad():
        z=torch.cat([m.encode(torch.tensor(x[i:i+256]).to(dev)).cpu() for i in range(0,8000,256)])
    # ★ 채널별로 정규화해야 한다. 전체 std 만 1 로 맞추면 채널별 평균이 ±1 까지
    #   치우쳐 있어(실측: mean [-0.72,-0.11,1.17,-0.76], std [0.41,1.03,0.46,0.35])
    #   N(0,I) 에서 출발하는 diffusion 이 학습되지 않는다.
    #   KL 정규화가 없는 AE 라 잠재가 제멋대로이므로 명시적으로 맞춰준다.
    mu=z.mean((0,2,3),keepdim=True); sd=z.std((0,2,3),keepdim=True)
    torch.save(m.state_dict(),p); np.savez(pm,sec=sec,mu=mu.numpy(),sd=sd.numpy())
    log(f"[AE] 1회성 학습 {sec:.0f}s | 채널평균 {[round(float(v),2) for v in mu.flatten()]}"
        f" 채널std {[round(float(v),2) for v in sd.flatten()]}")
    return m, sec, (mu,sd)

# ----------------------------------------------------------------- 확산 모델
def sin_emb(t,dim=128):
    half=dim//2
    f=torch.exp(-math.log(10000)*torch.arange(half,device=t.device).float()/(half-1))
    a=t[:,None]*f[None,:]
    return torch.cat([torch.sin(a),torch.cos(a)],1)

class ResBlk(nn.Module):
    def __init__(s,ch,emb):
        super().__init__(); s.n1=nn.GroupNorm(8,ch); s.c1=nn.Conv2d(ch,ch,3,padding=1)
        s.n2=nn.GroupNorm(8,ch); s.c2=nn.Conv2d(ch,ch,3,padding=1); s.e=nn.Linear(emb,ch)
    def forward(s,x,e):
        h=s.c1(F.silu(s.n1(x)))+s.e(F.silu(e))[:,:,None,None]
        return x+s.c2(F.silu(s.n2(h)))

class Attn(nn.Module):
    def __init__(s,ch):
        super().__init__(); s.n=nn.GroupNorm(8,ch); s.qkv=nn.Conv2d(ch,ch*3,1); s.o=nn.Conv2d(ch,ch,1); s.ch=ch
    def forward(s,x):
        # 직접 구현한 batched matmul 이 cuBLAS 에서 깨져서(CUBLAS_STATUS_INVALID_VALUE)
        # PyTorch 내장 SDPA 를 쓴다. 수식은 동일한 single-head self-attention.
        B,C,H,W=x.shape
        q,k,v=s.qkv(s.n(x)).reshape(B,3,C,H*W).unbind(1)
        q,k,v=[t.transpose(1,2).unsqueeze(1).contiguous() for t in (q,k,v)]   # [B,1,HW,C]
        o=F.scaled_dot_product_attention(q,k,v).squeeze(1).transpose(1,2).reshape(B,C,H,W)
        return x+s.o(o)

class CondUNet(nn.Module):
    """픽셀(3ch,32) / 잠재(4ch,16) 공용. n_down 과 attention 위치만 다르다."""
    def __init__(s,in_ch,size,base=None,emb=128,nd=None):
        base = base or BASE
        super().__init__(); s.emb=emb
        s.y=nn.Embedding(11,emb)   # 10 = null (classifier-free guidance 용)
        s.t=nn.Sequential(nn.Linear(emb,emb),nn.SiLU(),nn.Linear(emb,emb))
        s.inp=nn.Conv2d(in_ch,base,3,padding=1)
        # nd 를 명시할 수 있게 열어둔다. 기본값(size>=32 면 2)은 그대로라 기존 결과는 안 바뀐다.
        # 왜 필요한가: 16x16 잠재는 nd=1 이 되어 3.2M, 32x32 픽셀은 nd=2 라 13.4M 이다.
        # 잠재가 지면 "공간이 작아서" 인지 "모델이 1/4 이라서" 인지 구분이 안 된다.
        _nd_env = os.environ.get("ND","")
        s.nd = nd if nd is not None else (int(_nd_env) if _nd_env else (2 if size>=32 else 1))
        s.r1=ResBlk(base,emb); s.d1=nn.Conv2d(base,base*2,4,2,1); s.r2=ResBlk(base*2,emb)
        s.a2=Attn(base*2) if ATTN else nn.Identity()
        if s.nd==2:
            s.d2=nn.Conv2d(base*2,base*4,4,2,1); s.r3=ResBlk(base*4,emb)
            s.u2=nn.ConvTranspose2d(base*4,base*2,4,2,1); s.r4=ResBlk(base*2,emb)
        s.u1=nn.ConvTranspose2d(base*2,base,4,2,1); s.r5=ResBlk(base,emb)
        s.out=nn.Conv2d(base,in_ch,3,padding=1)
    def forward(s,x,t,y):
        e=s.t(sin_emb(t,s.emb)+s.y(y))
        h1=s.r1(s.inp(x),e); h2=s.a2(s.r2(s.d1(h1),e))
        if s.nd==2:
            h3=s.r3(s.d2(h2),e); h2=s.r4(s.u2(h3)+h2,e)
        return s.out(s.r5(s.u1(h2)+h1,e))

class EMA:
    """★ 없으면 diffusion 샘플 품질이 무너진다.
    최초 실행에서 EMA 를 빠뜨려 픽셀·잠재 모두 30k step 후 정확도 10%(무작위)에
    머물렀다. MNIST 쪽 baseline 스크립트는 EMA(0.999) 모델로 평가한다 — 동일하게 맞춘다."""
    def __init__(s,m,decay=0.9995):
        s.d=decay; s.sh={k:v.detach().clone() for k,v in m.state_dict().items()}
    @torch.no_grad()
    def update(s,m):
        for k,v in m.state_dict().items():
            if s.sh[k].dtype.is_floating_point: s.sh[k].mul_(s.d).add_(v.detach(),alpha=1-s.d)
            else: s.sh[k].copy_(v.detach())
    @torch.no_grad()
    def copy_to(s,m): m.load_state_dict(s.sh,strict=True)


def cosine_abar(T):
    x=torch.linspace(0,T,T+1,device=dev)
    ac=torch.cos(((x/T)+0.008)/1.008*math.pi*0.5)**2; ac=ac/ac[0]
    b=(1-(ac[1:]/ac[:-1])).clamp(1e-4,0.999)
    return torch.cumprod(1-b,0)
ABAR=cosine_abar(T_DIFF)

@torch.no_grad()
def ddim(model,y,shape,steps=DDIM):
    x=torch.randn(y.size(0),*shape,device=dev)
    idx=torch.linspace(T_DIFF-1,0,steps,device=dev).long()
    for i in range(len(idx)-1):
        ti,tj=idx[i].item(),idx[i+1].item()
        eps=model(x,torch.full((y.size(0),),ti/(T_DIFF-1),device=dev),y)
        at,as_=ABAR[ti],ABAR[tj]
        x0=(x-torch.sqrt(1-at)*eps)/torch.sqrt(at)
        x=torch.sqrt(as_)*x0+torch.sqrt(1-as_)*eps
    return x

# ----------------------------------------------------------------- 실행
def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    x,y=cifar()
    probe=Probe(x,y)
    real_acc=float((probe(torch.tensor(x[-2000:]))==y[-2000:]).mean()*100)
    log(f"[PROBE] 실제 이미지 {real_acc:.1f}% (상한)")

    ae_sec=0.0; norm=None; ae=None
    if a.which=="latent":
        ae,ae_sec,norm=get_ae(x)
        mu,sd=norm
        with torch.no_grad():
            Z=torch.cat([ae.encode(torch.tensor(x[i:i+256]).to(dev)).cpu()
                         for i in range(0,len(x),256)])
            Z=(Z-mu)/sd                                  # 채널별 정규화
            rec=ae.decode((Z[-2000:]*sd+mu).to(dev)).cpu()
        log(f"[AE] 정규화 후 채널std {[round(float(Z[:,c].std()),3) for c in range(Z.shape[1])]}")
        ceil=float((probe(rec)==y[-2000:]).mean()*100)
        log(f"[AE] 복원 천장 {ceil:.1f}%  (잠재 {tuple(Z.shape[1:])})")
        data=Z.numpy(); shape=(AE_LAT_CH,AE_LAT_HW,AE_LAT_HW)
    else:
        ceil=real_acc
        data=(x*2-1); shape=(3,32,32)

    model=CondUNet(shape[0],shape[1]).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    ema=EMA(model)
    dl=DataLoader(TensorDataset(torch.tensor(data),torch.tensor(y,dtype=torch.long)),
                  batch_size=BATCH,shuffle=True,drop_last=True,num_workers=0)
    log(f"[{a.which}] UNet 파라미터 {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # ── 생성기와 center guidance 를 고를 수 있게 한다.
    #    기존 CIFAR 실험은 DDPM + λ=0 만 돌렸는데, MNIST/Fashion 격자에서 그 조합이
    #    잠재 공간의 최악 구석이었다 (MNIST AE 잠재: DDPM λ=0 62.65% vs RF λ=6 99.65%).
    #    최선 조합(RF + λ=6)으로도 CIFAR 이 실패하는지 확인해야 결론이 성립한다.
    GEN=os.environ.get("GEN","ddpm").lower()
    LAM=float(os.environ.get("LAM","0"))
    # classifier-free guidance. 조건부 생성 품질의 표준 기법인데 여태 안 쓰고 있었다.
    # 학습 때 P_UNCOND 확률로 라벨을 지우고, 생성 때 조건부/무조건부를 CFG_W 로 섞는다.
    # 주의: CFG 는 λ 와 마찬가지로 **정확도를 사고 다양성을 파는** 손잡이다.
    # 생성물을 남긴다. 안 남기면 FID·다양성을 재려고 몇 시간씩 재학습해야 한다 (실제로 그랬다).
    TAG=os.environ.get("TAG","")
    SAVE_SAMPLES=bool(TAG)
    P_UNCOND=float(os.environ.get("P_UNCOND","0"))
    CFG_W=float(os.environ.get("CFG_W","1"))
    log(f"[{a.which}] 생성기={GEN.upper()}  center_lambda={LAM:g}  "
        f"CFG(p_uncond={P_UNCOND:g}, w={CFG_W:g})  nd={os.environ.get('ND','기본')}")

    def guided(m):
        """classifier-free guidance 를 건 모델처럼 행동하는 래퍼.
        eps_w = eps_uncond + w*(eps_cond - eps_uncond).  w=1 이면 원래 조건부와 같다."""
        if CFG_W == 1.0 or P_UNCOND == 0:
            return m
        class G(torch.nn.Module):
            def __init__(s_): super().__init__(); s_.m=m
            def forward(s_,x,t,y):
                c=s_.m(x,t,y); u=s_.m(x,t,torch.full_like(y,10))
                return u+CFG_W*(c-u)
        return G().to(dev).eval()

    ct=rt=None
    if LAM>0:                                   # 클래스별 중심·반경 (평탄화한 잠재 기준)
        flat=data.reshape(len(data),-1)
        cs=[];rs=[]
        for d in range(10):
            pnt=flat[y==d]; c=pnt.mean(0); cs.append(c)
            rs.append(float(np.quantile(np.linalg.norm(pnt-c,axis=1),0.9)))
        ct=torch.tensor(np.stack(cs),dtype=torch.float32,device=dev)
        rt=torch.tensor(np.array(rs),dtype=torch.float32,device=dev)

    def cg_loss(z0_hat,yy):
        d_=torch.norm(z0_hat.reshape(z0_hat.size(0),-1)-ct[yy],dim=1)
        return ((d_/rt[yy].clamp_min(1e-6))**2).mean()

    def lam_at(st):
        """B.center_lambda_schedule 과 같은 모양 — 40%부터 켜고 90% 이후 최종값."""
        p_=st/a.max_steps; base=LAM*0.20
        if p_<0.40: return 0.0
        if p_<0.60:
            u=(p_-0.40)/0.20; return base*(0.5-0.5*math.cos(math.pi*u))
        return base if p_<0.90 else LAM

    @torch.no_grad()
    def rf_sample(m,yy,shp,nfe=80):
        z=torch.randn(yy.size(0),*shp,device=dev); dt=1.0/nfe
        for i in range(nfe):
            k1=m(z,torch.full((yy.size(0),),i*dt,device=dev),yy)
            k2=m(z+dt*k1,torch.full((yy.size(0),),(i+1)*dt,device=dev),yy)
            z=z+0.5*dt*(k1+k2)
        return z

    rows=[]; it=iter(dl); step=0; t_train=0.0
    out=os.environ.get("OUT_CSV", f"{RESULT}/cifar_speed_{a.which}_seed{a.seed}.csv")
    while step<a.max_steps:
        try: xb,yb=next(it)
        except StopIteration: it=iter(dl); xb,yb=next(it)
        xb,yb=xb.to(dev,non_blocking=True),yb.to(dev,non_blocking=True)
        torch.cuda.synchronize(); t0=time.time()
        y_true=yb                       # center guidance 는 진짜 라벨로 걸어야 한다
        keep=None
        if P_UNCOND>0:      # CFG 학습 — 일부 표본을 무조건부로 본다
            drop=torch.rand(yb.size(0),device=dev)<P_UNCOND
            yb=torch.where(drop,torch.full_like(yb,10),yb)
            keep=~drop      # null 표본에는 "그 클래스 중심으로" 가 정의되지 않는다
        if GEN=="ddpm":
            ti=torch.randint(0,T_DIFF,(xb.size(0),),device=dev)
            eps=torch.randn_like(xb); ab=ABAR[ti].view(-1,1,1,1)
            xt=torch.sqrt(ab)*xb+torch.sqrt(1-ab)*eps
            eh=model(xt,ti.float()/(T_DIFF-1),yb)
            loss=F.mse_loss(eh,eps)
            z0h=(xt-torch.sqrt(1-ab)*eh)/torch.sqrt(ab)
        else:                                   # rectified flow
            x0=torch.randn_like(xb); tt=torch.rand(xb.size(0),device=dev)
            tv=tt.view(-1,*([1]*(xb.dim()-1)))
            xt=(1-tv)*x0+tv*xb
            vh=model(xt,tt,yb)
            loss=F.mse_loss(vh,xb-x0)
            z0h=xt+(1-tv)*vh
        if LAM>0:
            lm=lam_at(step+1)
            if lm>0:
                if keep is None:
                    loss=loss+lm*cg_loss(z0h,y_true)
                elif keep.any():                     # 조건부 표본에만 건다
                    loss=loss+lm*cg_loss(z0h[keep],y_true[keep])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); ema.update(model)
        torch.cuda.synchronize(); t_train+=time.time()-t0
        step+=1
        if step%EVAL_EVERY==0 or step==a.max_steps:
            em=CondUNet(shape[0],shape[1]).to(dev); ema.copy_to(em); em.eval()
            gm=guided(em)
            keep_imgs=[] if (SAVE_SAMPLES and step==a.max_steps) else None
            c=0; t_gen=0.0
            for d in range(10):
                yy=torch.full((N_EVAL,),d,device=dev,dtype=torch.long)
                torch.cuda.synchronize(); g0=time.time()
                s=ddim(gm,yy,shape) if GEN=="ddpm" else rf_sample(gm,yy,shape)
                img=(ae.decode((s.cpu()*sd+mu).to(dev)).cpu() if a.which=="latent"
                 else ((s.clamp(-1,1)+1)/2).cpu())
                torch.cuda.synchronize(); t_gen+=time.time()-g0
                if keep_imgs is not None: keep_imgs.append(img.detach().cpu())
                c+=int((probe(img)==d).sum())
            acc=c/(N_EVAL*10)*100
            rows.append(dict(space=a.which,seed=a.seed,step=step,train_sec=round(t_train,1),
                             accuracy=acc,real_acc=real_acc,ae_ceiling=ceil,
                             gen_sec_per1000=round(t_gen/(N_EVAL*10)*1000,3),
                             onetime_sec=round(ae_sec,1)))
            if keep_imgs:
                sd_=f"{ROOT}/eval_cache/samples"; os.makedirs(sd_,exist_ok=True)
                np.savez_compressed(f"{sd_}/full_cifar_{TAG}.npz",
                                    imgs=torch.cat(keep_imgs).numpy().astype(np.float16),
                                    ys=np.repeat(np.arange(10),N_EVAL).astype(np.int16))
                torch.save(em.state_dict(), f"{SAVE}/cifar_{TAG}_ema.pt")
                log(f"  [저장] 생성물 {N_EVAL*10}장 + 체크포인트 → {TAG}")
            log(f"  step {step:6d} | acc {acc:5.1f}%  학습 {t_train:6.0f}s  "
                f"생성 {rows[-1]['gen_sec_per1000']:.2f}s/1000")
            pd.DataFrame(rows).to_csv(out,index=False,encoding="utf-8-sig")
            del em,gm; torch.cuda.empty_cache(); model.train()
    log(f"저장: {out}")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--which",choices=["pixel","latent"],required=True)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--max-steps",type=int,default=30000)
    main(ap.parse_args())
