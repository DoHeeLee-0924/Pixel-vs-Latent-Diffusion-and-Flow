import sys,json,csv
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.models import resnet18
from PIL import Image,ImageDraw
ROOT=Path('/home/ldh3122/SCLAB_2026FW/Experience/imagenette')
OUT=Path(__file__).parent
RUN=Path('/data/ldh3122/imagenette_official_adm64_v1/run')
NAMES=['tench','English springer','cassette player','chain saw','church','French horn','garbage truck','gas pump','golf ball','parachute']
torch.set_num_threads(4)
net=resnet18(weights=None,num_classes=10).eval()
net.load_state_dict(torch.load(ROOT/'artifacts/classifier_256_resnet18_scratch_seed42/best.pt',map_location='cpu',weights_only=False)['model'])
rows=[]; cache={}
with torch.inference_mode():
 for step in [20000,50000]:
  for weights in ['raw','ema']:
   for seed in [31001,31002,31003]:
    d=torch.load(RUN/f'step_{step:09d}/{weights}_seed{seed}_samples.pt',map_location='cpu',weights_only=False)
    x=d['images'].float();y=d['labels'];pred=[];probs=[]
    for i in range(0,100,10):
     z=F.interpolate(x[i:i+10],(256,256),mode='bicubic',align_corners=False).clamp(-1,1)
     p=net(z).softmax(1);pred.extend(p.argmax(1).tolist());probs.extend(p.gather(1,y[i:i+10,None]).flatten().tolist())
    cache[step,weights,seed]=(x,y,pred)
    for i in range(100):
     rows.append(dict(step=step,weights=weights,seed=seed,index=i,target=int(y[i]),target_name=NAMES[y[i]],prediction=pred[i],prediction_name=NAMES[pred[i]],match=int(pred[i]==y[i]),target_probability=probs[i]))
    print(step,weights,seed,sum(pred[i]==int(y[i]) for i in range(100)),flush=True)
with (OUT/'predictions.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for weights in ['raw','ema']:
 for c in range(10):
  rec=dict(weights=weights,class_name=NAMES[c])
  for step in [20000,50000]:
   rr=[r for r in rows if r['step']==step and r['weights']==weights and r['target']==c]
   rec[str(step)]=dict(correct=sum(r['match'] for r in rr),n=len(rr))
  summary.append(rec)
(OUT/'class_summary.json').write_text(json.dumps(summary,indent=2))
# Each seed: all 100 samples, alternating 20k/50k rows, same positions.
for seed in [31001,31002,31003]:
 canvas=Image.new('RGB',(1200,20*142+40),'white');draw=ImageDraw.Draw(canvas)
 for c,name in enumerate(NAMES):draw.text((c*120+3,8),name,fill='black')
 for repetition in range(10):
  for si,step in enumerate([20000,50000]):
   x,y,pred=cache[step,'ema',seed]
   top=40+(2*repetition+si)*142
   for c in range(10):
    i=repetition*10+c
    arr=((x[i].clamp(-1,1)+1)*127.5).byte().permute(1,2,0).numpy()
    im=Image.fromarray(arr).resize((112,112),Image.Resampling.NEAREST)
    canvas.paste(im,(c*120,top))
    good=pred[i]==c
    draw.text((c*120,top+113),f'{step//1000}k CNN: {NAMES[pred[i]]}',fill='green' if good else 'red')
 canvas.save(OUT/f'paired_ema_seed{seed}.png')
print('DONE',flush=True)
