"""Complex orthonormal FFT loss on unclipped predicted clean images."""
import json
from pathlib import Path
import torch
import automatic as a

BASE=Path('/data/ldh3122/imagenette_fourier_v1')
LAMBDA=.25

def masks(device):
    f=torch.fft.fftfreq(64,device=device)
    radius=(f[:,None].square()+f[None,:].square()).sqrt()
    return torch.stack([radius<.125,(radius>=.125)&(radius<.25),radius>=.25])

def band_energy(error):
    power=torch.fft.fft2(error.float(),norm='ortho').abs().square().mean((0,1))
    bands=masks(error.device)
    return torch.stack([power[m].mean() for m in bands])

def experiment_config():
    return dict(lambda_aux=LAMBDA,fft='full complex fft2 norm=ortho; phase retained',
        bands_cycles_per_pixel=[0,.125,.25,'sqrt(.5)'],
        diagnosis=json.loads((BASE/'diagnosis.json').read_text()),
        uniform_control='base + .25 * clean-image MSE, evaluated with identical FFT computation',
        normalization='spectral coefficient weights have spatial-frequency mean 1',
        selection='double only the band with highest mean relative denoising error across baseline flow and diffusion; frozen before training')

class Auxiliary:
    def training_loss(self,net,x,y,p_uncond=.1,generator=None,**kwargs):
        def guide(pred,labels,step,max_steps):
            power=torch.fft.fft2((pred-x).float(),norm='ortho').abs().square()
            bands=masks(x.device)
            w=torch.ones((64,64),device=x.device)
            if self.variant=='spectral':
                chosen=json.loads((BASE/'diagnosis.json').read_text())['selected_band'] if not hasattr(self,'selected_band') else self.selected_band
                self.selected_band=chosen;w[bands[chosen]]=2.;w=w/w.mean()
            aux=(power*w).mean()
            self.last_fft=dict(aux_unscaled=aux.detach().item(),band_mse=[power[:,:,m].mean().detach().item() for m in bands])
            return LAMBDA*aux,LAMBDA
        return super().training_loss(net,x,y,p_uncond=p_uncond,generator=generator,guide=guide,**kwargs)

class FourierFlow(Auxiliary,a.FlowMatching):pass
class FourierDiffusion(Auxiliary,a.Diffusion):pass

def make_method(kind,variant):
    if variant=='original':
        return a.FlowMatching(device='cuda') if kind=='flow' else a.Diffusion(device='cuda',x0_clip=1.)
    method=FourierFlow(device='cuda') if kind=='flow' else FourierDiffusion(device='cuda',x0_clip=1.)
    method.variant=variant
    return method

@torch.no_grad()
def denoising_diagnostic(net,method,truth):
    x=truth[::10]; labels=torch.arange(10,device=x.device).repeat_interleave(10)
    signal=band_energy(x);rows=[]
    for tau in [.1,.3,.5,.7,.9]:
        g=torch.Generator(device=x.device).manual_seed(41001);predictions=[]
        for j in range(0,100,10):
            clean=x[j:j+10];y=labels[j:j+10]
            noise=torch.randn(clean.shape,device=x.device,generator=g)
            if isinstance(method,a.FlowMatching):
                xt=tau*noise+(1-tau)*clean
                pred=xt+tau*net(xt,torch.full((10,),tau,device=x.device),y)
            else:
                t=torch.full((10,),int(tau*method.T),device=x.device,dtype=torch.long)
                xt=method.sa[t,None,None,None]*clean+method.s1m[t,None,None,None]*noise
                pred=method._x0(net(xt,t.float()/method.T,y),xt,t)
            predictions.append(pred)
        error=band_energy(torch.cat(predictions)-x)
        rows.append(dict(noise_time=tau,band_mse=error.tolist(),relative_to_signal=(error/signal.clamp_min(1e-6)).tolist()))
    return dict(weights='ema',n=100,seed=41001,rows=rows,scope='paired training-subset denoising, not generation quality')
