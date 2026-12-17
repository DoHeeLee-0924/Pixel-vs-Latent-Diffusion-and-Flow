"""Evidence-backed report of morphology diagnostics. No training or evaluation."""
import base64,hashlib,html,io,json,os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl-morphology')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from weasyprint import HTML
R=Path(__file__).resolve().parents[1];A=R/'artifacts';O=R/'reports/morphology_20261124';O.mkdir(parents=True,exist_ok=True)
evidence={};sources={};pages=[]
def read(p):
 raw=p.read_bytes();sources[str(p.relative_to(R))]=hashlib.sha256(raw).hexdigest();d=json.loads(raw);evidence[str(p.relative_to(R))]=d;return d
def img(p,firstrow=False):
 raw=p.read_bytes();sources[str(p.relative_to(R))]=hashlib.sha256(raw).hexdigest();im=Image.open(io.BytesIO(raw)).convert('RGB')
 if firstrow:
  side=(im.width-2)//10-2
  im=im.crop((0,0,im.width,side+4))
 b=io.BytesIO();im.save(b,format='PNG');return '<img src="data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()+'">'
def table(head,rows):
 return '<table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
def page(title,body):pages.append('<section><h1>'+title+'</h1>'+body+'</section>')
def pct(x):return f'{100*x:.2f}%'
def dur(x):return f'{int(x//3600)}시간 {int(x%3600//60)}분 {x%60:.0f}초'
def p(s):return '<p>'+s+'</p>'
def pic(run,k,step=65000):return A/run/'plateau'/f'pixel_{k}'/f'step_{step:09d}'/'seed_31001.png'
ref=read(A/'automatic_v1/reference.json');ref64=read(A/'pixel64_diagnostic_v1/reference.json')
runs={'automatic_v1':'기존 Pixel','latent_first_v1':'Latent','pixel_unet16_v1':'U-Net 확장','pixel_unet16_schedule_v1':'노이즈·시간 분포 조정','pixel_unet16_multiscale_v1':'Multiscale loss','pixel64_diagnostic_v1':'64×64 전체 데이터'}
records={};means={}
for run,label in runs.items():
 read(A/run/'status.json')
 if (A/run/'config.json').exists():read(A/run/'config.json')
 for k in ['flow','diffusion']:
  prefix='latent' if run=='latent_first_v1' else 'pixel';q=A/run/f'{prefix}_{k}.json'
  records[run,k]=read(q)
  for q in sorted((A/run/'plateau'/f'{prefix}_{k}').glob('step_*/summary.json')):
   d=read(q);means[run,k,d['step']]=d
snapshot=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
page('Imagenette 생성 형태 붕괴 진단',p('실험 종합 보고서 · 2026-11-24 · 기록 기준 '+snapshot)+
 '<div class="box"><b>핵심 결과</b><br>분류 정확도 상승과 자연스러운 형태 생성은 일치하지 않았다. U-Net 확장, 노이즈 조정, multiscale loss만으로 형태 붕괴 해결을 입증하지 못했다. 64×64의 10·100장에서는 강한 암기가 관찰됐지만, 1,000장에서는 동일 20,000 step에서 구조 왜곡이 다시 나타났다.</div>'+
 table(['질문','현재 판단'],[['고해상도만의 문제인가?','64×64에서도 왜곡이 남아, 해상도만으로 설명하기 어렵다.'],['학습 파이프라인이 전혀 작동하지 않는가?','10·100장의 재현 성공은 그 가능성을 낮춘다. 모든 버그를 배제하지는 않는다.'],['무엇이 주원인인가?','데이터 다양성·모델 용량·최적화·이미지당 학습량을 아직 분리하지 못했다.'],['multigrid를 실제로 사용했는가?','아니다. 여러 해상도의 손실을 합산하는 multiscale loss를 시험했다.'],['다음 검증','1,000장 학습 연장으로 학습량 효과를 먼저 분리하고, 이후 모델 용량과 비교.']])+
 p('범위: 초기 Pixel/Latent 실험, AE·샘플러 진단, U-Net 확장, 두 목적함수 변경, 64×64 진단, 10·100·1,000장 과적합 진단. MNIST/Fashion/CIFAR 보고서는 별도 자료이며 본 보고서는 Imagenette 형태 문제를 중심으로 한다.'))
page('1. 데이터와 평가 기준',table(['항목','설정'],[['데이터','Imagenette, 10개 클래스'],['분할','학습 8,522장 / 검증 947장. 진단에 test 사용 없음.'],['256 입력','원본 RGB → 짧은 변 256 → 중앙 256×256 crop'],['64 입력','동일한 256 crop → bicubic 64×64 축소'],['CNN','동결한 256용 ResNet18. 생성 클래스와 예측 클래스의 일치율.'],['256 기준/목표',pct(ref['accuracy'])+' / '+pct(ref['target'])],['64 기준/목표',pct(ref64['accuracy'])+' / '+pct(ref64['target'])]])+
 p('64 입력은 다시 bicubic으로 256까지 확대해 기존 CNN에 넣었다. 실제 이미지의 정확도도 같은 방식으로 재측정했다. 64 전용 분류기의 성능이나 64 이미지의 분류 가능 상한을 뜻하지 않으며, 256 지표와 직접 비교할 수 없다.')+
 '<h2>같은 검증 이미지: 256 입력과 64 입력</h2>'+img(A/'pixel64_diagnostic_v1/validation_inputs_256.png')+img(A/'pixel64_diagnostic_v1/validation_inputs_64.png')+
 p('클래스 순서: tench, English springer, cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute. 64 그림은 nearest 확대 표시이며 CNN 입력 보간과 다르다.'))
rows=[]
for run in ['automatic_v1','latent_first_v1']:
 for k in ['flow','diffusion']:
  d=records[run,k];m=means[run,k,d['step']]
  rows.append([runs[run]+' '+k,f"{d['step']:,}",dur(d['train_seconds']),pct(m['mean_accuracy']),pct(d['confirm']['accuracy']) if d.get('confirm') else '미실시'])
page('2. 초기 Pixel·Latent 결과',table(['모델','평가 step','해당 step 학습 시간','5 seed 평균','10,000장 확인'],rows)+
 p('원래 목표는 동결 CNN 실제 정확도의 95%인 85.17%. Latent는 분류 목표에 도달했으나 형태 오류가 남았다. Pixel RF는 115,000 step까지 저장됐지만 일반 평가 완료 지점은 110,000 step이다. 표의 시간은 평가 완료 step 기준이며 최종 체크포인트 시간과 다르다.')+
 p('시간은 학습 데이터 로드·업데이트 기준이며 평가·저장·AE 준비 시간을 제외한다. Latent 비교의 시간 한도는 보류된 Pixel의 경과 학습 시간을 이용한 탐색적 한도였고, Pixel 목표 도달 시간은 아니었다.')+
 '<h2>Latent 생성에서도 남은 구조 문제</h2>'+img(A/'latent_first_v1/latent_flow_latest.png',True)+img(A/'latent_first_v1/latent_diffusion_latest.png',True)+p('위: Latent RF / 아래: Latent Diffusion. 기존 평가 저장 이미지의 첫 10장. 각 모델의 학습량은 다르다.'))
page('3. AE와 생성 과정 점검',p('2026-11-15 별도 진단은 네 모델, 26개 조건, 총 520장을 비교했다. 선택한 검증 20장에서 AE 복원은 큰 형태를 유지했고, 평균 PSNR은 30.246 dB였다. 전체 검증에서 AE 복원 CNN 정확도는 88.07%, 원본은 89.65%였다.')+
 img(A/'visual_diagnosis_v1/reconstruction_first5.png')+
 table(['검사','관찰과 한계'],[['수식·시간 방향 oracle','최대 종점 오차 5.96e-8 이하. 기본 일관성을 확인했지만 구현 전체나 학습된 벡터장의 품질을 보장하지 않는다.'],['생성 횟수·샘플러','100→400회, Euler/midpoint/DDIM 등의 변경만으로 전체 구조 왜곡이 해소되지 않았다.'],['CFG 2','일부 특징이 더 명확해졌지만 구조 오류가 남았다. 소수 이미지 관찰이다.'],['AE','실제 이미지 복원 성공이 생성 latent의 유효성이나 생성 품질까지 보장하지는 않는다.']])+
 p('근거: reports/visual_diagnosis_20261115.md. 지각적 관찰은 소수 샘플 진단이며 FID/KID나 체계적인 사람 평가를 수행한 결과가 아니다.'))
page('4. U-Net 확장 실험',table(['항목','기존 Pixel','확장 Pixel'],[['내부 공간 해상도','256→128→64→32','256→128→64→32→16'],['mult','(1,2,2,2)','(1,2,2,2,2)'],['파라미터','9,264,835','12,240,707'],['attention 모듈','1','6'],['학습 설정','base64 / batch16 / seed42','동일, 기본 노이즈·손실 유지']])+
 p('기존 attn_res=(16,8)은 Pixel 경로가 해당 크기에 도달하지 않아 중간층 외 attention이 없었다. 확장 실험은 깊이·파라미터 수·attention 수가 함께 변하므로 attention 하나의 인과 효과로 해석할 수 없다.')+
 '<h2>65,000 step: 확장 U-Net RF</h2>'+img(pic('pixel_unet16_v1','flow'),True)+
 '<h2>60,000 step: 확장 U-Net Diffusion</h2>'+img(pic('pixel_unet16_v1','diffusion',60000),True)+p('seed31001의 첫 10장. RF 65,000 / Diffusion 61,670 step에서 보류. 분류 지표는 일부 개선됐지만 구조 왜곡 해결은 확인하지 못했다.'))
page('5. 노이즈 조정과 multiscale loss',table(['조건','실제 구현'],[['노이즈 조정 / Diffusion','기본 cosine의 SNR을 1/16로 조정(기준 변64→256), zero terminal SNR과 v 예측 유지.'],['노이즈 조정 / RF','t=0 노이즈, t=1 데이터에서 t→t/(4−3t). 학습 시간 분포만 이동; 생성 시간 격자와 기존 샘플러는 유지.'],['Multiscale loss','예측값과 target을 256·128·64·32로 평균 pooling한 MSE를 가중합. 가중치 1/15,2/15,4/15,8/15.'],['손실 target','Diffusion v-target / RF velocity. 논문의 epsilon-target 구현과 완전히 같지는 않다.'],['공통','확장 U-Net, seed42, batch16, 새 초기화. RF·Diffusion 각각 최대110,000 step.']])+
 '<div class="box"><b>명칭 정정</b><br>이 실험은 엄밀한 multigrid가 아니다. residual restriction, coarse-grid equation, prolongation correction을 구현하지 않았다. Fourier 변환 기반 학습도 실행하지 않았다. 따라서 multigrid/Fourier의 효과를 검증한 결과라고 부를 수 없다.</div>'+
 p('SNR 배율과 multiscale 가중치는 하나의 탐색 설정이다. 손실의 주파수별 비중과 수치 크기가 달라졌고 별도 학습률 탐색은 하지 않았다. 낮은 성능을 해당 기법 전체의 실패로 일반화할 수 없다.')+
 p('참고: <a href="https://arxiv.org/html/2301.11093v2">Simple Diffusion</a> 3.1–3.3절, <a href="https://arxiv.org/html/2403.03206v1">Scaling Rectified Flow Transformers</a> 3.1·5.3.2절. 본 보고서는 기존 코드·로그에 근거한 구현 기록이다.'))
rows=[]
for run in ['pixel_unet16_v1','pixel_unet16_schedule_v1','pixel_unet16_multiscale_v1']:
 rows.append([runs[run],pct(means[run,'flow',65000]['mean_accuracy']),pct(means[run,'diffusion',60000]['mean_accuracy'])])
page('6. 동일 step 비교와 현재 기록',table(['조건','RF 65,000 / 5 seed','Diffusion 60,000 / 5 seed'],rows)+
 p('동일 step, 동일 고정 seed 5개×1,000장 기준. 학습 seed는 하나이므로 다중 학습 반복에 대한 통계적 결론은 아니다.')+
 table(['조건/모델','최신 평가 step','5 seed 평균','해당 step 학습 시간'],[[runs[run]+' '+k,f"{max(s for rr,kk,s in means if rr==run and kk==k):,}",pct(means[run,k,max(s for rr,kk,s in means if rr==run and kk==k)]['mean_accuracy']),dur(means[run,k,max(s for rr,kk,s in means if rr==run and kk==k)]['train_seconds'])] for run in ['pixel_unet16_schedule_v1','pixel_unet16_multiscale_v1'] for k in ['flow','diffusion']])+
 p('최신 기록은 보고서 작성 시점의 스냅샷이다. 노이즈 조정은 실행 중이며 이후 결과가 바뀔 수 있다. Multiscale은 두 모델70,000 step 체크포인트를 보존하고 보류했으며, Diffusion70,000의 고정5seed 평가는 중간에 중단됐다. 완료된 summary만 표에 사용했다.')+
 p('현재 분류 지표에서는 시험한 조정이 확장 U-Net 기준을 일관되게 능가하지 못했다. 그러나 분류 일치율 자체는 형태·다양성 평가를 대체하지 않는다.'))
for k in ['flow','diffusion']:
 page('7. 256 생성 비교 — '+('RF' if k=='flow' else 'Diffusion'),p('동일65,000 step / seed31001 / 클래스순 첫10장. 아래 네트워크 결과는 생성 결과를 선별하지 않고 저장 그리드 첫 행을 사용했다.')+
 '<h2>노이즈·시간 분포 조정</h2>'+img(pic('pixel_unet16_schedule_v1',k),True)+
 '<h2>Multiscale loss</h2>'+img(pic('pixel_unet16_multiscale_v1',k),True)+
 p('색·질감과 일부 물체 윤곽은 나타나지만, 인체·동물·기계 부품의 일관성이 충분하지 않은 예시가 남는다. 이 한 seed의 예시는 정량적인 시각 품질 순위를 정하는 근거가 아니다.'))
rows=[]
for k in ['flow','diffusion']:
 d=means['pixel64_diagnostic_v1',k,110000];rows.append([k,'110,000',pct(d['mean_accuracy']),dur(d['train_seconds'])])
page('8. 같은 데이터의 64×64 진단',table(['모델','step','5 seed 평균','순수 학습 시간'],rows)+
 p('전체8,522장을64×64로 학습. 확장 모델의 층 수·파라미터 수를 유지하고 attention 위치를 상대적 단계에 맞춰(4,2)로 변경했다. 내부64→32→16→8→4. 따라서 공간 크기와 연산량은 달라지며 완벽히 모든 요인을 고정한 해상도 비교는 아니다.')+
 p('RF·Diffusion 모두110,000 step 예산으로 종료. 실제64입력의 CNN 기준63.57%, 참고 목표60.39%. 목표 달성을 종료 조건으로 사용하지 않았다.')+
 '<h2>RF 110,000</h2>'+img(pic('pixel64_diagnostic_v1','flow',110000),True)+
 '<h2>Diffusion 110,000</h2>'+img(pic('pixel64_diagnostic_v1','diffusion',110000),True)+p('최종 첫10장, seed31001. 64에서도 형태 문제가 관찰되므로 해상도 하나만으로 원인을 설명하기 어렵다.'))
small={}
for n in [10,100,1000]:
 run=f'overfit{n}_64_v1';read(A/run/'config.json');read(A/run/'status.json')
 for k in ['flow','diffusion']:
  d=read(A/run/k/'step_000020000/summary.json');small[n,k]=d
rows=[]
for n in [10,100,1000]:
 for k in ['flow','diffusion']:
  d=small[n,k];xs=[x for x in d['results'] if x['weights']=='ema'];rows.append([n,k,'20,000',dur(d['train_seconds']),f"{sum(x['mean_psnr'] for x in xs)/len(xs):.2f} dB",f'{20000*16/n:,.0f}회'])
page('9. 10→100→1,000장 진단 설계',table(['학습 장수','모델','step','학습 시간','EMA PSNR','이미지당 평균 노출'],rows)+
 p('모두64×64, 클래스 균형, seed42, batch16, 같은12,240,707-parameter U-Net, 20,000 updates. 큰 부분집합은 작은 부분집합을 포함한다. 무작위 복원추출이므로 노출 횟수는 기대값이다.')+
 p('생성 입력은 원본 이미지가 아니라 랜덤 노이즈와 클래스 번호이다. 10장은 클래스당 원본이 하나이므로 그 원본과 직접 비교했다. 100·1,000장은 생성 후 같은 클래스에서 픽셀 MSE가 가장 작은 원본을 찾았다. 이 그림의 위 행은 사후에 매칭한 원본이지 생성 시 입력한 원본이 아니다.')+
 p('10장은 seed당10장, 100·1,000장은 seed당100장, 각각3개 고정seed에서 raw/EMA를 평가했다. PSNR은 [-1,1] 범위의 peak-to-peak4/MSE로 계산한 이미지별 dB 평균이다. 최근접 PSNR은 암기 진단이며 새 이미지의 지각적 품질 점수가 아니다.')+
 '<div class="box">같은20,000 step에서1,000장은100장보다 이미지당 노출이1/10이다. 따라서1,000장 결과 악화를 모델 용량 부족으로 단정할 수 없다. 학습량과 데이터 다양성의 영향이 함께 변했다.</div>')
for n in [10,100,1000]:
 note={10:'클래스당1장. 두 방법에서 원본을 거의 그대로 재현해, 기본 학습·생성 경로의 암기 가능성을 확인했다.',100:'클래스당10장. 상당수 생성이 원본과 매우 유사하다. 이는 일반화 성공이 아니라 암기 가능성에 대한 증거이다.',1000:'클래스당100장. 같은20,000 step에서 원본과의 유사도가 크게 낮아지고 구조 왜곡이 다시 나타난다. 원본과 다르다는 이유로 일반화 성공이라 볼 수 없다.'}[n]
 body=p(note)
 for k in ['flow','diffusion']:
  body+='<h2>'+k.upper()+' · 20,000 step · EMA</h2>'+img(A/f'overfit{n}_64_v1'/k/'step_000020000/ema_seed31001.png')
 body+=p('위 행: 학습 원본(100·1,000장은 최근접 매칭) / 아래 행: 생성. seed31001의 첫10장. 확대·색보정·생성 보정 없이 저장 이미지를 사용했다.')
 if n==100:
  vals=[]
  for k in ['flow','diffusion']:
   xs=[x for x in small[n,k]['results'] if x['weights']=='ema'];u=set(i for x in xs for i in x['nearest_training_indices']);vals.append(k+f' {len(u)}/100')
  body+=p('3seed 총300생성에서 최근접으로 선택된 원본 수: '+', '.join(vals)+'. 전체 원본을 정확히 재현했다는 뜻은 아니며 최근접 배정에 기반한 제한적인 다양성 진단이다.')
 page(f'10. {n:,}장 최종 생성 결과',body)
page('11. 결론과 후속 비교',table(['현재 말할 수 있는 것','아직 말할 수 없는 것'],[['작은10·100장 집합을 암기하고 생성할 수 있다.','전체 학습·샘플링 구현이 완벽하게 검증됐다.'],['U-Net 확장만으로 시각적 문제 해결을 입증하지 못했다.','U-Net보다 multigrid/Fourier가 우수하다.'],['64에서도 형태 문제가 남는다.','해상도가 전혀 영향을 주지 않는다.'],['1,000장에서 같은update 수의 재현이 어려워졌다.','모델 용량 부족이 유일한 원인이다.'],['CNN 목표와 시각적 품질이 분리된다.','CNN 목표 달성=자연스러운 생성 성공이다.']])+
 '<h2>우선순위</h2><ol><li>1,000장 체크포인트를 이어 학습해 형태·최근접 유사도의 변화 확인. 200,000 step은100장20,000과 평균 노출을 맞추는 하나의 비교점이며 자동 실행한 계획은 아니다.</li><li>학습량을 고정한 모델 용량 비교와, 연산시간을 고정한 비교를 구분한다.</li><li>암기와 생성 품질을 분리해 기록한다. 고정 생성 그리드, 최근접 원본, 미사용 검증분포와의 품질·다양성 지표를 함께 사용한다.</li><li>기법 추가보다 관찰된 실패 조건을 먼저 좁힌다. Cascade·Fourier·엄밀한 multigrid는 아직 제안 단계다.</li></ol>'+
 p('이 보고서 작성은 읽기와 산출물 생성만 수행했다. 실행 중인 실험을 변경하거나 추가 학습을 시작하지 않았다.'))
page('12. 근거와 재현 경로',p('모든 수치는 evidence.json에 JSON 원문과 파일 SHA-256을 저장했다. 작성 시각: '+snapshot)+
 table(['실험','artifacts 하위 폴더'],[[v,k] for k,v in runs.items()]+[[f'{n}장 진단',f'overfit{n}_64_v1'] for n in [10,100,1000]])+
 p('구현: scripts/automatic.py, plateau.py, unet16_ablation.py, highres_objectives.py, pixel64_diagnostic.py, overfit10.py, overfit100.py, overfit1000.py. 원자료는 해당 폴더의 config.json, status.json, summary.json 및 생성 PNG이다.')+
 p('기존 진단 문서: reports/visual_diagnosis_20261115.md. 이전 비교보고서: reports/comparison_20261116/Imagenette_Pixel_Latent_보고서.pdf.')+
 p('표의5seed는 생성 평가seed이며 독립적으로 학습한5개 모델을 의미하지 않는다. 최신 step과 평가 완료 step은 구분했다. 생성 예시는 클래스순 첫10장을 사용했으며, 좋은 결과만 선별하지 않았다.'))
for name in ['automatic.py','plateau.py','unet16_ablation.py','highres_objectives.py','pixel64_diagnostic.py','overfit10.py','overfit100.py','overfit1000.py']:
 q=R/'scripts'/name;sources[str(q.relative_to(R))]=hashlib.sha256(q.read_bytes()).hexdigest()
q=R/'reports/visual_diagnosis_20261115.md';sources[str(q.relative_to(R))]=hashlib.sha256(q.read_bytes()).hexdigest()
css='''@page{size:A4;margin:15mm;@bottom-left{content:"Imagenette 형태 붕괴 진단 · 2026-11-24";font-size:8pt;color:#566;}@bottom-right{content:counter(page)" / "counter(pages);font-size:8pt;}}body{font-family:"Noto Sans CJK KR",sans-serif;font-size:10pt;line-height:1.6;color:#172d42}section{break-before:page}section:first-child{break-before:auto}h1{font-size:22pt;margin:0 0 5mm;line-height:1.3}h2{font-size:13pt;margin:4mm 0 2mm}p{margin:3mm 0}img{width:100%;height:auto;margin:3mm 0}table{width:100%;border-collapse:collapse;font-size:9pt;margin:4mm 0}th,td{padding:2.5mm;border-bottom:1px solid #d7e2ea;vertical-align:top;text-align:left}th{background:#e9f0f7}.box{background:#edf3fa;border-left:3px solid #376c9a;padding:4mm;margin:4mm 0}a{color:#27679a}li{margin:3mm 0}'''
body='<html lang="ko"><meta charset="utf-8"><title>Imagenette 형태 붕괴 실험 종합 보고서</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>'
name='Imagenette_형태붕괴_실험종합보고서';(O/(name+'.html')).write_text(body)
HTML(string=body,base_url=str(R)).write_pdf(O/(name+'.pdf'))
(O/'evidence.json').write_text(json.dumps(dict(snapshot=snapshot,records=evidence,sha256=sources),ensure_ascii=False,indent=2))
print(O, 'sections',len(pages))
