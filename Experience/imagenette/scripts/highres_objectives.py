"""Controlled objectives: resolution-shifted schedule OR multiscale loss.

Schedule arm: reference side 64, target 256 (linear ratio 4). RF only
changes training noise-level distribution, retaining the original sampler.
Multiscale arm: normalized inverse-side weights on prediction-target MSE;
uses v targets for diffusion and velocity targets for RF, not an exact
reproduction of Simple Diffusion's epsilon-target recipe.
"""
import torch
import torch.nn.functional as F
from gm.diffusion import Diffusion as BaseDiffusion, _drop
from gm.flow import FlowMatching as BaseFlow

SCALES = (256, 128, 64, 32)

def multiscale_mse(pred, target):
    weights = [1/s for s in SCALES]
    losses = []
    for s in SCALES:
        p = F.adaptive_avg_pool2d(pred.float(), (s,s))
        q = F.adaptive_avg_pool2d(target.float(), (s,s))
        losses.append(F.mse_loss(p,q))
    return sum(w*l for w,l in zip(weights, losses))/sum(weights)

class ShiftedDiffusion(BaseDiffusion):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # SNR_new = SNR_old / 4^2; preserve exact zero terminal SNR.
        ab = self.abar.double()
        ab = ab / (16.0*(1-ab)+ab)
        alpha = torch.cat([ab[:1], ab[1:]/ab[:-1]])
        self.abar = ab.float()
        self.betas = (1-alpha).float()
        self.sa = self.abar.sqrt()
        self.s1m = (1-self.abar).sqrt()

class ShiftedFlow(BaseFlow):
    def _sample_t(self, B, device, generator):
        t = super()._sample_t(B,device,generator)
        # Our t=0 is noise, t=1 is data: t' = t/(4-3t).
        # Equivalent to shifting noise coordinate tau -> 4*tau/(1+3*tau).
        return t/(4-3*t)

class MultiscaleDiffusion(BaseDiffusion):
    def training_loss(self, net, x0, y, p_uncond=.1, generator=None,
                      guide=None, step=0, max_steps=1):
        if guide is not None: raise ValueError('Guide unsupported in controlled ablation')
        B=x0.shape[0]
        t=torch.randint(0,self.T,(B,),device=x0.device,generator=generator)
        noise=torch.randn(x0.shape,device=x0.device,generator=generator,dtype=x0.dtype)
        sa=self.sa[t][:,None,None,None]; sn=self.s1m[t][:,None,None,None]
        xt=sa*x0+sn*noise
        target=noise if self.pred=='eps' else sa*noise-sn*x0
        out=net(xt,t.float()/self.T,_drop(y,net,p_uncond,generator))
        return multiscale_mse(out,target)

class MultiscaleFlow(BaseFlow):
    def training_loss(self, net, x1, y, p_uncond=.1, generator=None,
                      guide=None, step=0, max_steps=1):
        if guide is not None or self.ot: raise ValueError('Unsupported ablation option')
        x0=torch.randn(x1.shape,device=x1.device,generator=generator,dtype=x1.dtype)
        t=self._sample_t(x1.shape[0],x1.device,generator);tb=t[:,None,None,None]
        xt=(1-(1-self.sigma_min)*tb)*x0+tb*x1
        target=x1-(1-self.sigma_min)*x0
        pred=net(xt,1-t,_drop(y,net,p_uncond,generator))
        return multiscale_mse(pred,target)

PROTOCOLS = {
 'schedule':dict(diffusion_snr_multiplier=1/16,reference_side=64,target_side=256,
                 rf_training_time='uniform t mapped to t/(4-3*t); t=0 noise',
                 rf_sampling='unchanged uniform grid; training-distribution ablation only',
                 loss='original MSE'),
 'multiscale':dict(scales=list(SCALES),weights=[1/15,2/15,4/15,8/15],
                   loss='weighted mean pooled prediction-target MSE; diffusion v and RF velocity',
                   schedule='unchanged',note='adaptation, not exact epsilon-loss paper reproduction')}

def install(api, variant):
    if variant=='schedule': api.Diffusion,api.FlowMatching=ShiftedDiffusion,ShiftedFlow
    elif variant=='multiscale': api.Diffusion,api.FlowMatching=MultiscaleDiffusion,MultiscaleFlow
    else: raise ValueError(variant)
