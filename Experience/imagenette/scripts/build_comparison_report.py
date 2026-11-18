"""Build a self-contained Korean report from frozen Imagenette records and images."""
import base64
import hashlib
import html
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/comparison_20261116'
ART = ROOT / 'artifacts'
OUT.mkdir(parents=True, exist_ok=True)
sources = {}


def read(path):
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def duration(seconds):
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{int(h)}시간 {int(m):02d}분 {s:04.1f}초'


def pct(x):
    return f'{100*x:.2f}%'


def embed(im):
    stream = io.BytesIO()
    im.save(stream, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()


def grid(tiles, labels):
    canvas = Image.new('RGB', (1280, 280*((len(tiles)+4)//5)), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 14)
    for i,(tile,label) in enumerate(zip(tiles,labels)):
        x,y=(i%5)*256,(i//5)*280
        draw.text((x+4,y+3),label,font=font,fill='#24334c')
        canvas.paste(tile,(x,y+24))
    return canvas


manifest = read(ROOT/'manifests/split.json')
ref = read(ART/'automatic_v1/reference.json')
hold = read(ART/'automatic_v1/pixel_hold.json')
recon = read(ART/'latent_first_v1/reconstruction.json')
ae_done = read(ART/'ae_256_z4x64_w64_seed42/done.json')
models = []
for space in ['pixel','latent']:
    for kind in ['flow','diffusion']:
        name=f'{space}_{kind}'
        folder=ART/('automatic_v1' if space=='pixel' else 'latent_first_v1')
        record=read(folder/f'{name}.json')
        diag=read(folder/'plateau'/name/f'step_{record["step"]:09d}'/'summary.json')
        final=hold['checkpoints'][kind] if space=='pixel' else record
        im_path=folder/f'{name}_latest.png'
        sources[str(im_path.relative_to(ROOT))]=hashlib.sha256(im_path.read_bytes()).hexdigest()
        im=Image.open(im_path).convert('RGB')
        assert im.size==(2582,1034), (im_path,im.size)
        tiles=[im.crop((2+(i%10)*258,2+(i//10)*258,258+(i%10)*258,258+(i//10)*258)) for i in range(20)]
        labels=[f'{i%10+1}. {manifest["classes"][i%10]["name"]}' for i in range(20)]
        picture=grid(tiles,labels)
        picture.save(OUT/f'{name}_20.png')
        models.append(dict(name=name,title=f'{space.title()} {kind.title()}',space=space,kind=kind,
                           record=record,diag=diag,final=final,image=embed(picture)))

# Class-wise first training example: preserve full source frame, and show the actual training crop.
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
source_tiles,train_tiles,paths=[],[],[]
for i,c in enumerate(manifest['classes']):
    row=next(r for r in manifest['splits']['train'] if r['label']==i)
    path=ROOT/'data/imagenette2-320'/row['path']
    im=Image.open(path).convert('RGB')
    sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    thumb=im.copy();thumb.thumbnail((256,256))
    tile=Image.new('RGB',(256,256),'white')
    tile.paste(thumb,((256-thumb.width)//2,(256-thumb.height)//2))
    source_tiles.append(tile)
    train_tiles.append(TF.center_crop(TF.resize(im,256,InterpolationMode.BICUBIC),[256,256]))
    paths.append(row['path'])
labels=[f'{i+1}. {c["name"]} / source' for i,c in enumerate(manifest['classes'])]
labels += [f'{i+1}. {c["name"]} / input 256' for i,c in enumerate(manifest['classes'])]
original_grid=grid(source_tiles+train_tiles,labels)
original_grid.save(OUT/'original_and_input.png')

css='''
@page { size:A4; margin:16mm 16mm 17mm; @bottom-left {content:"Imagenette · Pixel / Latent 비교 | 2026-11-16";font-size:8pt;color:#64748b;} @bottom-right{content:counter(page) " / " counter(pages);font-size:8pt;color:#64748b;} }
*{box-sizing:border-box} body{font-family:"Noto Sans CJK KR",sans-serif;color:#18263c;font-size:10pt;line-height:1.6;margin:0}
section{break-before:page} section:first-of-type{break-before:auto} h1{font-size:25pt;line-height:1.3;margin:4mm 0 5mm} h2{font-size:19pt;margin:0 0 4mm} h3{font-size:12pt;margin:5mm 0 2mm} p{margin:2mm 0 3mm}
.eyebrow{font-size:9pt;font-weight:bold;letter-spacing:1px;color:#26689d}.lead{font-size:12pt}.muted,.caption{color:#52647a;font-size:9pt}.box{background:#edf4fa;border-left:3px solid #2d6f9e;padding:3mm 4mm;margin:4mm 0}.warn{background:#fff6e7;border-left-color:#ba7c23}
table{width:100%;border-collapse:collapse;margin:3mm 0;font-size:9pt}th,td{padding:2.2mm;border-bottom:1px solid #dce4ec;text-align:left;vertical-align:top}th{background:#eaf0f6;font-weight:bold} .small{font-size:8.5pt}img{width:100%;height:auto;display:block;margin:2mm 0} .gallery{width:100%}.metrics td:first-child{width:36%;color:#52647a}.source{font-family:monospace;font-size:7.5pt;overflow-wrap:anywhere}li{margin:2mm 0}a{color:#236993}
section:last-of-type{font-size:9pt;line-height:1.5}section:last-of-type td,section:last-of-type th{padding:1.6mm}
'''
pages=[]
rows=''
for m in models:
    r=m['record']; f=m['final']
    rows+=f'<tr><td><b>{m["title"]}</b></td><td>{r["step"]:,}</td><td>{pct(r["scan"]["accuracy"])}</td><td>{pct(r["confirm"]["accuracy"]) if r["confirm"] else "미실시"}</td><td>{pct(m["diag"]["mean_accuracy"])}</td></tr>'
time_rows=''.join(f'<tr><td>{m["title"]}</td><td>{m["final"]["step"]:,}</td><td>{duration(m["final"]["train_seconds"])}</td><td>{"목표 도달·종료" if m["space"]=="latent" else "목표 미도달·보류"}</td></tr>' for m in models)
pages.append(f'''<section><div class="eyebrow">EXPERIMENT REPORT · 2026-11-16</div><h1>Imagenette 256×256<br>Pixel·Latent 생성 실험 비교</h1>
<p class="lead">원본 이미지, CNN 분류 기준, 목표 정확도, 생성 결과와 누적 학습 시간을 정리한 보고서입니다.</p>
<div class="box"><b>원본 CNN 정확도 {pct(ref['accuracy'])} → 목표 {pct(ref['target'])}</b><br>목표 = 원본 validation CNN 정확도 × 0.95<br>{ref['accuracy']*100:.6f}% × 0.95 = {ref['target']*100:.6f}%</div>
<h3>CNN 기준 생성 정확도</h3><table><tr><th>모델</th><th>평가 step</th><th>일반 평가<br>1,000장</th><th>확인 평가<br>10,000장</th><th>고정 5 seed<br>평균</th></tr>{rows}</table>
<p class="caption">고정 seed 진단은 seed당 1,000장입니다. 목표 도달은 일반 평가 통과 후 10,000장 확인 평가로 판정합니다. 표의 정확도는 평가 이미지 전체 기준이며 아래 예시 이미지 20장만의 점수가 아닙니다.</p>
<h3>최종 저장 시점의 누적 학습 시간</h3><table><tr><th>모델</th><th>저장 step</th><th>학습 시간</th><th>상태</th></tr>{time_rows}</table>
<div class="box warn"><b>Pixel Flow의 평가 시점과 저장 시점이 다릅니다.</b><br>정확도·생성 그림은 110,000 step, 보류 체크포인트와 최종 누적 시간은 115,000 step입니다. 110,000 step의 학습 시간은 {duration(models[0]['record']['train_seconds'])}입니다.</div>
<p class="small">학습 시간에는 학습 데이터 로딩과 가중치 업데이트가 포함됩니다. 평가·체크포인트 저장·CNN/AE 준비·Latent 인코딩 시간은 제외됩니다. Pixel은 목표 미도달이므로 기록된 시간은 목표 도달 시간이 아닙니다.</p></section>''')
pages.append(f'''<section><div class="eyebrow">01 · DATA & REFERENCE</div><h2>원본 이미지와 CNN 기준</h2>
<p>Imagenette의 10개 클래스, 학습 입력 256×256입니다. 저장된 320px 버전 소스를 짧은 변 256으로 축소한 뒤 중앙을 256×256으로 자릅니다.</p>
<p class="caption">위 두 줄: 원본 프레임을 비율 유지해 축소 표시. 아래 두 줄: 같은 사진의 실제 학습 입력. 학습 split에서 클래스별 첫 사진을 선택했으며 좋은 예시를 선별하지 않았습니다.</p>
<img src="{embed(original_grid)}">
<p class="small">클래스: 물고기(tench), 개(English springer), 카세트 플레이어, 전기톱, 교회, 호른, 쓰레기 수거차, 주유기, 골프공, 낙하산.</p>
<div class="box">CNN: ResNet-18, 무작위 초기화 후 학습. <b>원본 validation 947장 정확도 {pct(ref['accuracy'])}</b>입니다. 목표는 절대 정확도 95%가 아니라 이 기준값의 95%인 <b>{pct(ref['target'])}</b>입니다.</div>
<p class="small">데이터 분할: train 8,522 / validation 947 / held-out test 3,925장. 원본 예시는 train 이미지이며, 89.65%는 예시 10장이 아닌 validation 전체의 정확도입니다. 이 보고서는 test 성능을 주장하지 않습니다.</p></section>''')
for number,m in enumerate(models,2):
    r=m['record'];f=m['final'];islatent=m['space']=='latent'
    note='목표 통과한 10,000장 확인 평가에서 저장한 첫 20장입니다.' if islatent else '마지막 완료된 1,000장 일반 평가에서 저장한 첫 20장입니다.'
    details=f'<tr><td>생성 이미지 / 평가 step</td><td>{r["step"]:,} step · 출력 256×256</td></tr>'
    details+=f'<tr><td>해당 평가 시점 학습 시간</td><td><b>{duration(r["train_seconds"])}</b></td></tr>'
    details+=f'<tr><td>CNN 일반 평가 / 확인 평가</td><td>{pct(r["scan"]["accuracy"])} (1,000장) / <b>{pct(r["confirm"]["accuracy"])+" (10,000장)" if r["confirm"] else "확인 평가 미실시"}</b></td></tr>'
    details+=f'<tr><td>고정 5 seed 평균 / 목표</td><td>{pct(m["diag"]["mean_accuracy"])} / {pct(ref["target"])}</td></tr>'
    details+=f'<tr><td>최종 저장 / 판정</td><td>{f["step"]:,} step · {"목표 도달·종료" if islatent else "목표 미도달·보류"}</td></tr>'
    extra=f'<p class="small"><b>보류 시점 총 학습 시간: {duration(f["train_seconds"])}.</b> 위 그림·정확도는 110,000 step이고, 115,000 step에서는 완료된 일반 평가가 없습니다.</p>' if m['name']=='pixel_flow' else ''
    sampler='Euler-SDE, churn=0.760' if m['kind']=='flow' else 'DDPM'
    pages.append(f'''<section><div class="eyebrow">0{number} · GENERATED RESULTS</div><h2>{m['title']}</h2><table class="metrics">{details}</table>{extra}
<p class="caption">{note} 클래스당 2장으로 재배열했습니다. 각 2줄이 10개 클래스 1회분입니다. {sampler}, NFE=100, CFG=1의 원래 평가 결과이며 진단용 CFG=2 결과를 섞지 않았습니다.</p>
<img class="gallery" src="{m['image']}">
<p class="small">CNN 정확도는 생성 시 지정한 클래스를 CNN이 맞힌 비율입니다. 형태의 자연스러움이나 사진 품질을 직접 측정한 비율이 아닙니다.</p></section>''')
perclass=''
for i,c in enumerate(manifest['classes']):
    values=[]
    for m in models:
        score=m['record']['confirm'] or m['record']['scan']
        values.append(pct(score['per_class_accuracy'][i]))
    perclass+=f'<tr><td>{html.escape(c["name"])}</td>'+''.join(f'<td>{v}</td>' for v in values)+'</tr>'
pages.append(f'''<section><div class="eyebrow">06 · INTERPRETATION & PROVENANCE</div><h2>결과 해석과 비교 범위</h2>
<p><b>Latent Flow와 Latent Diffusion은 CNN 기준 목표를 달성했습니다.</b> Pixel 두 모델은 목표 미도달 상태로 보류했습니다. 생성 이미지에는 네 모델 모두 형태 왜곡이 남아 있으므로, CNN 목표 달성을 시각적 품질 확보와 동일하게 해석하면 안 됩니다.</p>
<h3>클래스별 CNN 생성 정확도</h3><table class="small"><tr><th>클래스</th><th>Pixel Flow</th><th>Pixel Diff.</th><th>Latent Flow</th><th>Latent Diff.</th></tr>{perclass}</table>
<p class="caption">Pixel: 일반 평가 1,000장(클래스당 100장). Latent: 확인 평가 10,000장(클래스당 1,000장). 표본 수와 평가 seed가 다르므로 작은 차이를 확정적인 우열로 해석하지 않습니다.</p>
<h3>시간과 모델 비교 시 주의점</h3><ul>
<li>Pixel Flow {duration(hold['checkpoints']['flow']['train_seconds'])}, Pixel Diffusion {duration(hold['checkpoints']['diffusion']['train_seconds'])}는 보류까지의 누적 시간입니다. 목표 도달시간의 배수 비교는 아직 성립하지 않습니다.</li>
<li>Latent 실행은 방법별 Pixel 보류 시간을 임시 상한으로 사용한 탐색 실험입니다. AE 준비 완료 기록은 별도 {duration(ae_done['seconds'])}이고, 생성 모델 학습 시간에는 포함되지 않습니다. AE 복원 validation CNN 정확도는 {pct(recon['accuracy'])}입니다.</li>
<li>실행 GPU는 RTX A6000 48GB 1장(GPU 1), 배치 16, FP32입니다. Pixel/Latent 모델 파라미터는 9.26M/9.93M이며 attention 모듈 수는 1개/11개입니다. 같은 설정 문자열이어도 해상도에 따른 실제 구조 차이가 있습니다.</li>
<li>단일 학습 seed=42 결과입니다. 고정 5 seed는 생성 평가 seed 반복이며 독립적인 학습 5회가 아닙니다.</li></ul>
<h3>근거 기록</h3><p class="source">artifacts/automatic_v1/reference.json · pixel_hold.json · pixel_flow.json · pixel_diffusion.json<br>artifacts/latent_first_v1/latent_flow.json · latent_diffusion.json · reconstruction.json<br>각 run의 *_latest.png 및 plateau/*/step_*/summary.json</p>
<p class="small">동봉된 evidence.json에 사용한 수치와 원본 파일 SHA-256을 기록했습니다. HTML에는 이미지가 포함돼 있어 단독으로 열 수 있습니다. 별도 진단 보고서: visual_diagnosis_20261115.md.</p></section>''')
document='<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Imagenette Pixel·Latent 비교 보고서</title><style>'+css+'</style></head><body>'+''.join(pages)+'</body></html>'
htmlpath=OUT/'Imagenette_Pixel_Latent_보고서.html'
pdfpath=OUT/'Imagenette_Pixel_Latent_보고서.pdf'
htmlpath.write_text(document)
HTML(string=document,base_url=str(OUT)).write_pdf(pdfpath)
evidence=dict(date='2026-11-16',reference=ref,pixel_hold=hold,reconstruction=recon,ae_preparation=ae_done,
              models=[{k:v for k,v in m.items() if k!='image'} for m in models],original_example_paths=paths,
              source_sha256=sources,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              generation_image_selection='first 20 of the original saved 40; no quality-based selection')
(OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
print(pdfpath)
print(htmlpath)
