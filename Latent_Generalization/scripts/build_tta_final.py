"""Rebuild five-seed TTA statistics and integrate them into the existing RQ1 report."""
import csv,json,re,statistics as st
from pathlib import Path
B=Path(__file__).resolve().parents[1];O=B/'results'/'online_tta_5seed'
manifest=json.loads((O/'manifest.json').read_text())
R=[json.loads((O/(x['run']+'.done.json')).read_text()) for x in manifest]
assert len(R)==230 and len({r['run'] for r in R})==230
index={r['run']:r for r in R};groups={}
for r in R:
 seed=int(re.search(r'_seed(\d+)_online$',r['run']).group(1));r['seed']=seed
 key=re.sub(r'_seed\d+_online$','',r['run']);groups.setdefault(key,[]).append(r)
 assert (r['accuracy']>=r['target'])==(r['status']=='reached')
 if r['space']!='pixel':
  cap=max(index[f"{r['dataset']}_{m}_seed{seed}_online"]['train_seconds'] for m in ['diffusion','flow'])
  assert abs(cap-r['cap_seconds'])<1e-6
  assert r['train_seconds']<=cap+2
for rs in groups.values():assert {r['seed'] for r in rs}==set(range(5))
def stats(v):
 return (st.mean(v),st.stdev(v) if len(v)>1 else None,min(v),max(v)) if v else (None,)*4
def fmt(v,n=2):return '—' if v is None else f'{v:.{n}f}'
def mean_sd(v):
 a,s,lo,hi=stats(v);return f'{fmt(a)} ± {fmt(s)}' if v else '—'
def label(name):
 s=name.split('-',1)[1] if '-' in name else 'pixel'
 return s.replace('lat','AE ').replace('gpca','Global PCA ').replace('pca','Patch PCA ').replace('umap','UMAP ').replace('kl',' +KL')
lines=['# 최종 온라인 TTA 결과 및 시간 변동성 — 2026-10-16','',
'46조건 × seed 0~4 = **230개 완료**. 목표 도달 **99개**, 해당 seed의 픽셀 기준 시간 내 미도달 **131개**.','',
'## 측정 기준','',
'- 목표는 데이터셋별 실제 테스트 이미지 분류 정확도 × 0.95: MNIST 94.7055%, Fashion 90.3735%, CIFAR 89.3665%.',
'- 확산·흐름을 독립 학습하며 첫 평가 도달 시 종료한다. 각 seed의 공통 상한은 해당 seed의 픽셀 확산·흐름 도달 학습시간 중 최댓값이다.',
'- MNIST/Fashion은 1,000 step, CIFAR는 5,000 step마다 10,000장 평가한다. 상한 도달 시 추가 최종 평가한다. NFE 100, CFG 1, DDPM / Euler-SDE churn 0.760.',
'- 시간은 학습시간이며 평가·저장·표현공간 준비 비용은 제외한다. 평가용 생성 seed는 0으로 고정하고, 표현공간 캐시와 평가 분류기를 고정한 상태에서 생성모델 학습 seed만 반복했다.',
'- ±는 **표본 표준편차(ddof=1)**이며 신뢰구간이 아니다. 도달 시간은 **성공 실행만의 조건부 평균**이다. 미도달 시간을 0이나 상한 도달로 치환하지 않는다. 성공이 1회면 표준편차는 산출하지 않는다.',
'- 도달 시간은 평가 간격으로 이산화된 첫 관측값이다. seed 차이와 실행 환경의 속도 변동이 함께 포함되며, 근접한 시간 차이를 통계적 우열로 단정하지 않는다.','',
'## 최종 해석','',
'**MNIST:** AE와 UMAP은 두 방법 모두 모든 seed에서 목표에 도달했다. 준비 비용을 제외한 학습시간은 픽셀보다 짧았다. 패치 PCA는 모든 seed에서 시간 상한 내 미도달했다.','',
'**Fashion:** AE 1×16×16은 확산·흐름 각각 4/5회 도달했으나 픽셀과 시간이 비슷했다. AE 4×8×8 확산은 1/5회만 도달했고 나머지 잠재 조건은 모두 미도달했다. 안정적인 학습시간 이득은 확인되지 않았다.','',
'**CIFAR:** AE 4×16×16은 확산·흐름 모두 5/5회 도달했다. 동일 seed·동일 방법의 픽셀 대비 시간 비율 평균은 확산 0.748, 흐름 0.799로 각각 약 25%, 20% 적었다. 다른 잠재공간은 모두 해당 seed의 시간 상한 내 미도달했다.','',
'이 결과는 고정 표현공간에서 생성모델 학습 seed에 대한 재현성이다. 새로운 데이터셋·표현학습 seed로의 일반화나 생성 다양성의 동등성을 입증하지 않는다.','',
'## 조건별 도달 시간 변동성','']
export=[]
for ds in ['mnist','fashion','cifar']:
 lines += [f'### {ds}','', '| 공간 | 방법 | 도달/5 | 도달 학습시간 평균 ± SD (분) | 최소–최대 (분) | 픽셀 대비 비율 평균 ± SD |','|---|---|---:|---:|---:|---:|']
 for key,rs in sorted(groups.items()):
  if rs[0]['dataset']!=ds:continue
  hits=[r for r in rs if r['status']=='reached'];t=[r['train_seconds']/60 for r in hits]
  ratios=[r['train_seconds']/index[f"{ds}_{r['method']}_seed{r['seed']}_online"]['train_seconds'] for r in hits]
  a,s,lo,hi=stats(t);ra,sd,_,_=stats(ratios)
  lines.append(f"| {label(key)} | {rs[0]['method']} | {len(hits)}/5 | {mean_sd(t)} | {fmt(lo)}–{fmt(hi)} | {mean_sd(ratios)} |")
  export.append(dict(condition=key,dataset=ds,method=rs[0]['method'],n=5,reached=len(hits),censored=5-len(hits),mean_minutes=a,sd_minutes=s,min_minutes=lo,max_minutes=hi,mean_paired_ratio=ra,sd_paired_ratio=sd))
 lines+=['']
lines+=['## Seed별 픽셀 기준 및 공통 상한','', '| 데이터 | seed | 픽셀 확산 (분) | 픽셀 흐름 (분) | 공통 상한 (분) |','|---|---:|---:|---:|---:|']
for ds in ['mnist','fashion','cifar']:
 for seed in range(5):
  d,f=[index[f'{ds}_{m}_seed{seed}_online']['train_seconds']/60 for m in ['diffusion','flow']]
  lines.append(f'| {ds} | {seed} | {d:.2f} | {f:.2f} | {max(d,f):.2f} |')
lines+=['','## 評価・준비 비용과 해석 범위'.replace('評価・','평가·'),'','아래는 성공·미도달을 모두 포함한 실행별 비용이다. 준비 비용은 캐시에 기록된 표현공간 준비 비용으로, 이번 실행에서 실제로 다시 지출한 벽시계와는 다르다. 표의 합계를 전체 작업 경과시간으로 해석하지 않는다.','', '| 데이터 | 실행 수 | 학습시간 합 (GPU시간) | 평가시간 합 (GPU시간) | 준비 비용 평균 (분/실행) |','|---|---:|---:|---:|---:|']
for ds in ['mnist','fashion','cifar']:
 rs=[r for r in R if r['dataset']==ds]
 lines.append(f"| {ds} | {len(rs)} | {sum(r['train_seconds'] for r in rs)/3600:.2f} | {sum(r['eval_seconds'] for r in rs)/3600:.2f} | {st.mean(r['prep_seconds'] for r in rs)/60:.2f} |")
lines+=['','최초 관측 도달 시점의 정확도만으로 생성 품질·다양성을 판단할 수 없다. 미도달은 이 시간 예산에서의 검열된 관측이며 영구적인 생성 불가능을 뜻하지 않는다.','', '원자료: `results/online_tta_5seed/*.done.json` 및 실행별 CSV. 재생성: `scripts/build_tta_final.py`.','']
section='\n'.join(lines)
(B/'온라인TTA_최종결과.md').write_text(section)
with (O/'variability.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(export[0]));w.writeheader();w.writerows(export)
# Preserve existing work and historical outputs; final interpretation is replaced explicitly.
p=B/'보고서_RQ1.ipynb';nb=json.loads(p.read_text());nb['cells']=[c for c in nb['cells'] if c.get('id')!='tta-final-20261016']
for c in nb['cells']:
 if c['cell_type']!='markdown':continue
 t=''.join(c['source'])
 if t.startswith('# 잠재공간 생성모델'):
  t=re.sub(r'2026-10-\d+[^\n]*· MNIST', '2026-10-16 최종 온라인 TTA 반영 · MNIST',t)
  note='\n\n> 최신 결론은 다음 5-seed 온라인 TTA 절을 기준으로 한다. 이후 기존 고정-step·고정시간 결과는 별도 질문에 대한 탐색 기록이며, 목표 도달 시간과 혼합하지 않는다.\n'
  if '최신 결론은 다음 5-seed' not in t:t+=note
 if t.startswith('---\n\n# 13. 결론'):
  t='# 13. 최종 결론 — 5-seed 온라인 TTA\n\n'+section.split('## 최종 해석\n\n')[1].split('## 조건별')[0]
 if t.startswith('# 14. 한계'):
  t='# 14. 한계와 남은 검증\n\n- 온라인 TTA는 46조건 모두 seed 0~4 반복을 완료했다. 기존 고정-step·시간맞춤 실험의 반복 수와 구분한다.\n- 표현공간과 분류기를 고정한 생성모델 seed 반복이며, 표현학습 자체의 변동성은 측정하지 않았다.\n- 준비·평가 비용을 제외한 학습시간이다. 짧은 MNIST 도달시간만으로 전체 파이프라인 속도 이득을 주장할 수 없다.\n- 고정 step 간격의 첫 관측 도달이며, Fashion처럼 상한 부근의 판정은 간격과 표본 오차에 민감하다.\n- 실패 실행은 시간 상한 내 미도달로 기록했다. 성공 실행 평균만으로 조건을 순위화하지 않는다.\n- 생성 다양성 평가와 새로운 데이터셋 검증은 남아 있다. 확산·흐름의 통계적 동등성을 검정한 것은 아니다.\n'
 if '# 9. RQ2' in t:t=t.replace('Diffusion vs Rectified Flow: 차이 없다','Diffusion vs Rectified Flow: 기존 최종 정확도 비교')+'\n\n온라인 TTA의 도달 시간·성공률은 보고서 앞부분의 5-seed 표를 따른다. 최종 정확도가 가깝다는 관찰이 도달 시간의 동등성을 뜻하지 않는다.\n'
 if t.startswith('**전부 1%p 안이고'):t='기존 고정 예산 결과에서는 최종 정확도 차이가 작았다. 이는 통계적 동등성 검정이 아니며, 온라인 TTA의 시간·도달 성공률 비교와 구분한다.\n'
 if t.startswith('**흐름도 확산과 구분되지 않는다.**'):t='기존 생성 예시의 시각적 유사성은 두 방법의 목표 도달 시간이나 통계적 동등성을 입증하지 않는다.\n'
 c['source']=t.splitlines(keepends=True)
nb['cells'].insert(1,dict(cell_type='markdown',id='tta-final-20261016',metadata={},source=section.splitlines(keepends=True)))
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
for name in ['전체결과.md','RQ1_압축공간.md']:
 p=B/name;t=p.read_text();start='<!-- FINAL_TTA_START -->';end='<!-- FINAL_TTA_END -->'
 t=re.sub(re.escape(start)+r'.*?'+re.escape(end)+'\n*','',t,flags=re.S)
 first,rest=t.split('\n',1)
 intro='\n\n'+start+'\n## 최종 온라인 TTA (2026-10-16)\n\n46조건 × 5 seed = 230개를 완료했다. MNIST AE·UMAP은 모두 5/5회 도달, Fashion은 안정적 시간 이득이 확인되지 않았고, CIFAR AE 4×16×16만 두 방법 모두 5/5회 도달했다.\n\n조건별 평균·표본 표준편차·범위·도달 횟수는 [온라인 TTA 최종결과](온라인TTA_최종결과.md)를 참조한다. 아래는 기존 고정 예산 탐색 기록이며 최신 TTA 결과와 구분한다.\n'+end+'\n'
 p.write_text(first+intro+rest)
print('Validated 230 results and paired caps; wrote 46 variability rows and updated report.')
for r in export:
 if r['condition'] in ['cifar_diffusion-lat4x16kl','cifar_flow-lat4x16kl','cifar_diffusion','cifar_flow']:print(r)
