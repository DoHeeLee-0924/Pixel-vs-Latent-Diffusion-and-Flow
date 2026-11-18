"""Exploratory latent run while pixel baseline is explicitly held, not reached."""
import fcntl
import json
import shutil
from types import SimpleNamespace
import torch
from torchvision.models import resnet18
import automatic as a

SOURCE = a.ROOT / 'artifacts' / 'automatic_v1'
a.RUN = a.ROOT / 'artifacts' / 'latent_first_v1'


def main():
    a.RUN.mkdir(exist_ok=True)
    # Shared lock prevents simultaneous execution of the held pixel pipeline.
    with (SOURCE/'pipeline.lock').open('a') as shared, (a.RUN/'pipeline.lock').open('a') as own:
        fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable')
            if (a.RUN/'STOP').exists():
                raise InterruptedError('Latent STOP present')
            torch.set_num_threads(4)
            config=json.loads((a.RUN/'config.json').read_text())
            args=SimpleNamespace(**config['arguments'])
            args.exploratory_caps=config['exploratory_caps']
            reference=json.loads((a.RUN/'reference.json').read_text())
            clf=resnet18(weights=None,num_classes=10).to(args.device).eval()
            clf.load_state_dict(a.load(reference['classifier'])['model'])
            aepath=a.preparation('ae',args)
            ae=a.AE(3,4,64,width=64,img=256,kl=True).to(args.device).eval()
            ae.load_state_dict(a.load(aepath)['model'])
            for p in ae.parameters():p.requires_grad_(False)
            a.status('latent_reconstruction_check')
            recon=a.real_score(clf,args,ae)
            recon.update(target=reference['target'],below_target=recon['accuracy']<reference['target'],
                         note='diagnostic only; does not stop latent training')
            a.write_json(a.RUN/'reconstruction.json',recon)
            cache=a.latent_cache(ae,args)
            while True:
                terminal=[a.train_chunk(kind,'latent',clf,reference,args,ae,cache) for kind in ('flow','diffusion')]
                if all(terminal):break
            a.status('completed',note='Exploratory latent comparison using paused pixel elapsed-time caps; pixel targets not reached')
        except InterruptedError as exc:
            a.status('paused',reason=str(exc))
        except Exception as exc:
            a.status('error',error=repr(exc))
            raise


if __name__=='__main__':main()
