"""Publish completed measurements only; identify any still-pending runs."""
import csv,json
from pathlib import Path
B=Path(__file__).resolve().parents[1]
records=[]
for p in sorted((B/'results').glob('*timecorrect20261007_complete.json')): records+=json.loads(p.read_text())
lines=['# MNIST·Fashion 시간 보정 (2026-10-07)','',f'완료: {len(records)//2}/4 학습 조건, {len(records)}/8 평가. 미완료 조건은 결과로 해석하지 않는다.','',
'기존 105k step 실험의 설정(seed 0, warmup 5000)을 유지하고, 픽셀 30k의 실측 학습 초에 맞춰 중단한다. 학습 초기화 비용은 기존 step 실험처럼 포함하고 체크포인트 저장 시간은 제외한다. 준비 비용은 기존 AE 학습 비용과 현재 사전 인코딩 비용을 합산한다. 이는 준비+학습 비용 비교이며 프로세스 로딩·평가·저장까지 포함한 전체 소요시간은 아니다. 픽셀의 warmup은 1500이므로 시간 보정이 모든 학습 설정의 동일성을 뜻하지 않는다.','',
'| 데이터 | 방법 | 예산 기준 | 픽셀 학습(분) | AE 학습(분) | AE 준비+학습(분) | 픽셀 정확도 | AE 정확도 | 차이 | unknown |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
for r in records:
 sampler='ddpm' if r['method']=='diffusion' else 'euler_sde_c0.76'
 p=B/'results'/f"cnn_{r['dataset']}_{r['method']}_seed0_s30000_{sampler}.csv"
 ref=next(x for x in csv.DictReader(p.open(encoding='utf-8-sig')) if x['kind']=='gen' and x['cls']=='ALL')
 r['pixel_accuracy']=float(ref['acc']);r['delta_pp']=100*(r['accuracy']-r['pixel_accuracy'])
 lines.append(f"| {r['dataset']} | {r['method']} | {r['mode']} | {r['pixel_train_seconds']/60:.3f} | {r['actual_train_seconds']/60:.3f} | {r['total_seconds']/60:.3f} | {r['pixel_accuracy']*100:.2f}% | {r['accuracy']*100:.2f}% | {r['delta_pp']:+.2f}%p | {r['unknown']*100:.2f}% |")
lines+=['','train_only는 학습 예산만 동일하고, prep_inclusive는 준비+학습 예산을 동일하게 맞춘다. 임계 시점 직후 첫 step에서 저장하므로 최대 한 step의 시간 오차가 있다. 정확도를 시간 비율로 환산하거나 보간하지 않는다.','', '기존 105k 결과는 초과 예산을 쓴 과거 실험으로 보존한다. 이번 측정 역시 seed 0 단일 실행이므로 동등성을 확정하지 않는다.']
(B/'시간보정_20261007.md').write_text('\n'.join(lines)+'\n')
if records:
 with (B/'results'/'timecorrect20261007_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print(f'Published {len(records)}/8 evaluations')
