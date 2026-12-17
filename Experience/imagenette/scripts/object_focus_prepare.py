"""Frozen, paired object-focus preprocessing of the existing 1000-image subset.

Masks are automatic pseudo-labels, not human ground truth. All conditions keep
all images; a failed mask falls back to the original and is explicitly recorded.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

BASE = Path('/data/ldh3122/imagenette_object_focus_v1')
sys.path.insert(0, str(BASE / 'deps'))
os.environ.setdefault('HF_HOME', str(BASE / 'cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from segment_anything import sam_model_registry, SamPredictor
from object_focus_matmul import install
from data import ROOT, MANIFEST, Images

PROMPTS = ['a fish', 'a dog', 'a cassette player', 'a chainsaw', 'a church building',
           'a French horn musical instrument', 'a garbage truck', 'a gasoline pump',
           'a golf ball', 'a parachute']
MODEL = 'CIDAS/clipseg-rd64-refined'

def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def extract(prob, rgb, predictor):
    mask = prob >= .35
    # CLIPSeg locates the class; SAM supplies candidate object boundaries.
    if prob.max() >= .40 and .015 <= mask.mean() <= .95:
        predictor.set_image(rgb)
        py,px=np.unravel_index(prob.argmax(),prob.shape)
        yy,xx=np.where(mask)
        box=np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])
        candidates,scores,_=predictor.predict(point_coords=np.array([[px,py]]),point_labels=np.array([1]),box=box,multimask_output=True)
        ranks=[]
        for candidate,score in zip(candidates,scores):
            overlap=(candidate & mask).sum()/max(1,(candidate | mask).sum())
            relevance=float(prob[candidate].mean()) if candidate.any() else 0.
            ranks.append(overlap + relevance + .2*float(score))
        mask=candidates[int(np.argmax(ranks))]
    components, n = ndimage.label(mask)
    if n:
        sizes = np.bincount(components.ravel()); sizes[0] = 0
        # Keep substantial disconnected pieces (e.g. wheels); remove tiny specks.
        keep = np.flatnonzero(sizes >= max(24, sizes.max() * .10))
        mask = np.isin(components, keep)
    area = float(mask.mean())
    flags = []
    if prob.max() < .40: flags.append('low_peak')
    if area < .015: flags.append('tiny_or_missing')
    if area > .95: flags.append('almost_entire_image')
    valid = .015 <= area <= .95 and prob.max() >= .40
    if not valid:
        return mask, (0, 0, 256, 256), flags, False
    yy, xx = np.where(mask)
    size = min(256, int(np.ceil(max(xx.max()-xx.min()+1, yy.max()-yy.min()+1)*1.10)))
    left = min(256-size, max(0, int((xx.min()+xx.max()+1-size)/2)))
    top = min(256-size, max(0, int((yy.min()+yy.max()+1-size)/2)))
    return mask, (left, top, left+size, top+size), flags, True

def resize64(im):
    return TF.to_tensor(TF.resize(im, [64, 64], InterpolationMode.BICUBIC))*2-1

def main():
    p = argparse.ArgumentParser(); p.add_argument('--pilot', action='store_true'); args = p.parse_args()
    torch.set_num_threads(4)
    out = BASE / ('pilot' if args.pilot else 'dataset'); out.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT/'artifacts/overfit1000_64_v1/config.json').read_text())
    indices = config['train_indices']
    selected = [c*100+j for c in range(10) for j in range(3)] if args.pilot else list(range(1000))
    review_path=BASE/'pilot_review.json'
    rejected=set(json.loads(review_path.read_text()).get('manual_rejected_positions',[])) if review_path.exists() else set()
    ds = Images('train', size=256); low = Images('train', size=64)
    proc = CLIPSegProcessor.from_pretrained(MODEL, use_fast=False)
    install()  # Preprocessing only; separate-GEMM workaround checked against CPU.
    net = CLIPSegForImageSegmentation.from_pretrained(MODEL, attn_implementation='eager').cuda().eval()
    predictor=SamPredictor(sam_model_registry['vit_b'](checkpoint=str(BASE/'cache/sam_vit_b_01ec64.pth')).cuda().eval())
    records = []; tensors = {k:[] for k in ['original','crop','isolated']}
    previews = []; started = time.time()
    for pos in selected:
        idx = indices[pos]; x, label = ds[idx]
        im = TF.to_pil_image((x+1)/2)
        inputs = proc(text=[PROMPTS[label]], images=[im], return_tensors='pt')
        with torch.inference_mode():
            logits = net(**{k:v.cuda() for k,v in inputs.items()}).logits.float().reshape(1,1,352,352)
            prob = torch.nn.functional.interpolate(logits, (256,256), mode='bilinear', align_corners=False).sigmoid()[0,0].cpu().numpy()
        if not np.isfinite(prob).all(): raise RuntimeError('Nonfinite segmentation')
        mask, box, flags, valid = extract(prob, np.array(im), predictor)
        if pos in rejected:
            valid=False;box=(0,0,256,256);flags.append('visually_rejected_pilot_mask')
        isolated = np.array(im).copy()
        if valid: isolated[~mask] = 128
        crop = im.crop(box); isolated = Image.fromarray(isolated).crop(box)
        tensors['original'].append(low[idx][0])
        tensors['crop'].append(resize64(crop)); tensors['isolated'].append(resize64(isolated))
        np.save(out/f'mask_{pos:04d}.npy', mask)
        # Preserve 256px condition views for later paired latent/AE checks.
        for name, view in [('original', im), ('crop', crop), ('isolated', isolated)]:
            folder=out/name; folder.mkdir(exist_ok=True)
            view.resize((256,256), Image.Resampling.BICUBIC).save(folder/f'{pos:04d}.png')
        rec = dict(position=pos, train_index=idx, label=label, path=ds.rows[idx]['path'],
                   prompt=PROMPTS[label], box=box, mask_area=float(mask.mean()),
                   peak=float(prob.max()), flags=flags, applied=valid)
        records.append(rec)
        if args.pilot or pos%100 < 3:
            overlay=np.array(im).copy(); overlay[mask]=(overlay[mask]*.55+np.array([0,255,0])*.45).astype(np.uint8)
            previews.append((rec,[im,Image.fromarray(overlay),crop,isolated]))
        if len(records)%25==0:
            write_json(out/'progress.json',dict(done=len(records),total=len(selected),seconds=time.time()-started))
            print(f'prepared {len(records)}/{len(selected)}',flush=True)
    for offset in range(0,len(previews),10):
        page=previews[offset:offset+10]; canvas=Image.new('RGB',(4*160, len(page)*182),'white'); draw=ImageDraw.Draw(canvas)
        for r,(rec,views) in enumerate(page):
            draw.text((3,r*182), f"{rec['position']} {PROMPTS[rec['label']]} {'FALLBACK' if not rec['applied'] else ''}",fill='black')
            for col,view in enumerate(views): canvas.paste(view.resize((160,160)),(col*160,r*182+22))
        canvas.save(out/f'preview_{offset//10}.jpg')
    payload={k:torch.stack(v) for k,v in tensors.items()}; payload['labels']=torch.tensor([r['label'] for r in records])
    torch.save(payload,out/'views64.pt')
    write_json(out/'manifest.json',dict(model=MODEL,model_revision=net.config._commit_hash,threshold=.35,
        refinement='SAM ViT-B: point at CLIPSeg probability maximum and coarse-mask bounding box; rank 3 candidates by coarse IoU+mean semantic probability+0.2 SAM score',
        sam_checkpoint_sha256=hashlib.sha256((BASE/'cache/sam_vit_b_01ec64.pth').read_bytes()).hexdigest(),
        bbox_margin=1.10,background_rgb=[128]*3,records=records,seconds=time.time()-started,
        source_manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        fallback_count=sum(not r['applied'] for r in records),
        note='Automatic pseudo-masks; no human annotation. Same source256 center crop and matched box for crop/isolated. No samples dropped.'))
    print(json.dumps(dict(output=str(out),n=len(records),fallback=sum(not r['applied'] for r in records))),flush=True)

if __name__=='__main__': main()
