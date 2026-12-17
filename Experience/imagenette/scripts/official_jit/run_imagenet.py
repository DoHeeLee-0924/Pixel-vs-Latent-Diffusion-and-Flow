"""Launch untouched official JiT entry point after validating full ImageNet training data.
Default command matches README B/16 256 training on eight GPUs.
No data substitutions or changes to upstream code are made.
"""
import argparse, pathlib, subprocess, sys, os
p=argparse.ArgumentParser()
p.add_argument('--data-path',type=pathlib.Path,required=True)
p.add_argument('--output-dir',type=pathlib.Path,required=True)
p.add_argument('--upstream',type=pathlib.Path,default=pathlib.Path('/data/ldh3122/imagenette_jit256_v1/upstream'))
p.add_argument('--gpus',type=int,default=8)
p.add_argument('--batch-size',type=int,default=128)
p.add_argument('--dry-run',action='store_true')
a=p.parse_args()
train=a.data_path/'train'
if not train.is_dir(): p.error(f'Full ImageNet train directory is missing: {train}')
classes=sorted(x for x in train.iterdir() if x.is_dir())
if len(classes)!=1000: p.error(f'Expected 1000 ImageNet classes, found {len(classes)}')
n=sum(1 for d in classes for x in d.rglob('*') if x.suffix.lower() in {'.jpg','.jpeg','.png'})
if n!=1281167: p.error(f'Expected 1,281,167 ImageNet training images, found {n:,}; validate the dataset before proceeding')
if subprocess.check_output(['git','-C',str(a.upstream),'diff','HEAD','--'],text=True).strip():
 p.error('Upstream tracked code differs from its checked-out commit')
cmd=[sys.executable,'-m','torch.distributed.run',f'--nproc_per_node={a.gpus}','--nnodes=1','--node_rank=0','main_jit.py','--model','JiT-B/16','--proj_dropout','0.0','--P_mean','-0.8','--P_std','0.8','--img_size','256','--noise_scale','1.0','--batch_size',str(a.batch_size),'--blr','5e-5','--epochs','600','--warmup_epochs','5','--gen_bsz','128','--num_images','50000','--cfg','2.9','--interval_min','0.1','--interval_max','1.0','--output_dir',str(a.output_dir.resolve()),'--resume',str(a.output_dir.resolve()),'--data_path',str(a.data_path.resolve()),'--online_eval']
print(' '.join(cmd),flush=True)
if not a.dry_run:
 import torch
 if torch.cuda.device_count()<a.gpus: p.error('Insufficient visible GPUs for requested official configuration')
 a.output_dir.mkdir(parents=True,exist_ok=True)
 subprocess.run(cmd,cwd=a.upstream,check=True)
