import csv,json,fcntl,os
from pathlib import Path
B=Path(__file__).resolve().parents[1];GROUP=os.environ.get('TTA_OUTPUT','online_tta_20261010');O=B/'results'/GROUP
with (O/'summary.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 manifest=json.loads((O/'manifest.json').read_text());rows=[]
 lines=['# 온라인 목표 정확도 도달 시간 실험','', '목표: 실제 테스트 분류 정확도 × 0.95. 각 공간의 확산·흐름을 독립 측정한다.','', 'MNIST/Fashion 1,000 step, CIFAR 5,000 step 간격으로 10,000장 평가(NFE 100, CFG 1). 첫 도달 시 종료하며 학습시간에서 평가·저장·표현공간 준비 비용은 제외한다. 시간 상한은 데이터셋별 픽셀 두 방법의 도달 시간 중 최댓값이다. 상한에 도달하면 step 간격과 무관하게 최종 평가한다. 픽셀의 6시간 한도는 운영상 안전장치이며 미도달 시 해당 데이터셋의 잠재 실험을 진행하지 않는다.','', '평가용 생성 seed는 0으로 고정하고 생성모델 학습 seed를 반복한다. AE·PCA·UMAP 표현공간은 기존 캐시를 고정한다. 공통 warmup MNIST/Fashion 1500, CIFAR 5000. 기존 105k 시간맞춤 결과는 이 프로토콜의 결과가 아니다. 관측 간격 사이의 정확한 도달 시점은 알 수 없으며 첫 관측 도달 시각을 보고한다.','', '| 조건 | 상태 | step | 학습(분) | 평가(분) | 정확도 | 목표 | 상한(분) |','|---|---|---:|---:|---:|---:|---:|---:|']
 for spec in manifest:
  p=O/(spec['run']+'.done.json')
  if p.exists():
   r=json.loads(p.read_text());rows.append(r)
   lines.append(f"| {spec['source']} | {r['status']} | {r['step']} | {r['train_seconds']/60:.2f} | {r['eval_seconds']/60:.2f} | {r['accuracy']*100:.2f}% | {r['target']*100:.2f}% | {r['cap_seconds']/60:.2f} |")
  else:
   status='실패 (로그 확인)' if (O/(spec['run']+'.failed.json')).exists() else '대기/진행 중'
   lines.append(f"| {spec['source']} | {status} | | | | | | |")
 lines.insert(2,f'완료 {len(rows)}/{len(manifest)}조건 (도달 또는 시간 상한 종료).')
 (B/('온라인TTA_진행상황.md' if GROUP=='online_tta_20261010' else '온라인TTA_5seed_진행상황.md')).write_text('\n'.join(lines)+'\n')
 if rows:
  with (O/'summary.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 if GROUP=='online_tta_5seed':
  import re,statistics
  groups={}
  for r in rows:groups.setdefault(re.sub(r'_seed\d+_online$','',r['run']),[]).append(r)
  agg=['# 5-seed 재현성 요약','', '도달 시간은 성공 실행만의 조건부 통계이며 미도달을 0 또는 상한 도달로 대체하지 않는다. 도달 수와 완료 수를 함께 읽는다. 픽셀 대비 비율은 동일 seed·동일 방법의 픽셀 도달 시간을 분모로 쓴다.','', '| 조건 | 완료/5 | 도달/완료 | 미도달 | 성공 실행 평균 학습(분) | 성공 실행 평균 픽셀 대비 비율 |','|---|---:|---:|---:|---:|---:|']
  indexed={r['run']:r for r in rows}
  for name,rs in sorted(groups.items()):
   hits=[r for r in rs if r['status']=='reached'];ratios=[]
   for r in hits:
    seed=re.search(r'_seed(\d+)_online$',r['run']).group(1)
    ref=indexed.get(f"{r['dataset']}_{r['method']}_seed{seed}_online")
    if ref and ref['status']=='reached':ratios.append(r['train_seconds']/ref['train_seconds'])
   avg=f"{statistics.mean(r['train_seconds'] for r in hits)/60:.2f}" if hits else '—'
   ratio=f'{statistics.mean(ratios):.3f}' if ratios else '—'
   agg.append(f'| {name} | {len(rs)}/5 | {len(hits)}/{len(rs)} | {len(rs)-len(hits)} | {avg} | {ratio} |')
  (B/'온라인TTA_5seed_요약.md').write_text('\n'.join(agg)+'\n')
