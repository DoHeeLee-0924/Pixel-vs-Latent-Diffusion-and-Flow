"""Paired denoising diagnosis, not a generated-to-arbitrary-real-image FFT loss."""
import json
import hashlib
import torch
import automatic as a
import overfit1000 as old
from fourier_objective import BASE,band_energy,masks

@torch.no_grad()
def main():
    torch.set_num_threads(4);BASE.mkdir(parents=True,exist_ok=True)
    if (BASE/'diagnosis.json').exists():raise RuntimeError('Frozen diagnosis exists; do not overwrite')
    data=a.load('/data/ldh3122/imagenette_object_focus_v1/dataset/views64.pt')
    ids=torch.tensor([c*100+j for c in range(10) for j in range(0,100,10)])
    x=data['original'][ids].cuda();labels=data['labels'][ids].cuda()
    signal=band_energy(x);results=[];relatives=[]
    for kind in ['flow','diffusion']:
        ck=a.ROOT/'artifacts/overfit1000_64_v1'/kind/'step_000020000/ema.pt'
        # Use the latest matched original-input experiment as the diagnostic baseline.
        ck=__import__('pathlib').Path('/data/ldh3122/imagenette_object_focus_v1/pixel_runs/original')/kind/'step_000020000/ema.pt'
        net=old.make_net();net.load_state_dict(a.load(ck)['ema']);net.eval()
        method=a.FlowMatching(device='cuda') if kind=='flow' else a.Diffusion(device='cuda')
        rows=[]
        for tau in [.1,.3,.5,.7,.9]:
            predictions=[];g=torch.Generator(device='cuda').manual_seed(41001)
            for start in range(0,100,10):
                clean=x[start:start+10];y=labels[start:start+10]
                noise=torch.randn(clean.shape,device='cuda',generator=g)
                if kind=='flow':
                    xt=tau*noise+(1-tau)*clean
                    pred=xt+tau*net(xt,torch.full((10,),tau,device='cuda'),y)
                else:
                    t=torch.full((10,),int(tau*method.T),device='cuda',dtype=torch.long)
                    xt=method.sa[t,None,None,None]*clean+method.s1m[t,None,None,None]*noise
                    pred=method._x0(net(xt,t.float()/method.T,y),xt,t)
                predictions.append(pred)
            error=band_energy(torch.cat(predictions)-x)
            rows.append(dict(noise_time=tau,band_mse=error.tolist(),relative_to_signal=(error/signal.clamp_min(1e-6)).tolist()))
        mean=torch.tensor([r['relative_to_signal'] for r in rows]).mean(0);relatives.append(mean)
        results.append(dict(method=kind,checkpoint=str(ck),checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),rows=rows,mean_relative=mean.tolist()))
        del net;torch.cuda.empty_cache()
    aggregate=torch.stack(relatives).mean(0);chosen=int(aggregate.argmax())
    result=dict(n=100,indices=ids.tolist(),noise_seed=41001,band_names=['low','middle','high'],
        signal_band_energy=signal.tolist(),results=results,aggregate_relative=aggregate.tolist(),selected_band=chosen,
        interpretation='Paired clean-image denoising errors on a training subset. Relative frequency error is not evidence of semantic cause or generation quality. Native time coordinates are not matched SNR between methods.',
        spectral_weights_before_normalization=[2 if j==chosen else 1 for j in range(3)])
    a.write_json(BASE/'diagnosis.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
