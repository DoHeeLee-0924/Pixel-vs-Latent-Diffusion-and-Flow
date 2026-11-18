import json,csv,re,statistics as st,fcntl
from pathlib import Path
B=Path(__file__).resolve().parents[1];O=B/'results/latent_boundary_5seed';O.mkdir(exist_ok=True)
with (O/'summary.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 rows=[json.loads(p.read_text()) for p in sorted(O.glob('*_online.json'))];groups={}
 for r in rows:groups.setdefault(re.sub(r'_seed\d+_online$','',r['run']),[]).append(r)
 lines=['# 원래 latent 밀도·경계와 생성 실패: 5-seed 검증','',f'완료 {len(rows)}/200 모델 (40조건 × 학습 seed 0~4), 모델당 1,000개 생성점.','',
 '실제 기준 latent(클래스당 100개), 평가 분류기, 표현공간, 생성 난수 seed 20261016을 고정하고 생성모델 학습 seed만 바꿨다. 각 seed의 TTA 종료 모델을 사용하므로 종료 step·학습시간은 다를 수 있다.','',
 '밀도는 같은 클래스 실제 5-NN 평균 거리, 경계 점수는 d_same/(d_same+d_other)이며 d_other는 다른 클래스별 5-NN 평균 거리의 최솟값이다. 각각 클래스별 5분위로 나눠 클래스 구성 차이를 통제한다. 첫 구간과 마지막 구간은 상대 순위이므로 절대적으로 분포 밖이라는 뜻은 아니다.','',
 '실패 = unknown 또는 신뢰도 임계 이상 오분류. 정상·unknown·오분류는 상호 배타적이다. Δ = 마지막 구간 실패율 − 첫 구간 실패율. 표의 SD는 모델 5개 사이의 표본 표준편차이며 생성점 5,000개를 독립 모델처럼 합치지 않는다. 인과관계·새 데이터셋 일반화·표현학습 seed 변동성은 검증하지 않았다.','']
 export=[]
 for metric,title in [('density','밀집 → 희박'),('boundary','클래스 내부 → 다른 클래스 경계')]:
  complete=[rs for rs in groups.values() if len(rs)==5]
  allpos=sum(all(r['metrics'][metric]['failure']['delta']>0 for r in rs) for rs in complete)
  lines += [f'## {title}','',f'5개 seed 모두에서 실패율이 증가한 조건: {allpos}/{len(complete)} (5-seed 완료 조건 기준).','',
   '| 조건 | 완료/5 | 실패율 1구간→5구간 평균 | Δ 평균 ± SD (%p) | Δ 최소~최대 | 증가 seed 수 |','|---|---:|---|---|---|---:|']
  for key,rs in sorted(groups.items()):
   fs=[r['metrics'][metric]['failure'] for r in rs];ds=[100*f['delta'] for f in fs];sd=st.stdev(ds) if len(ds)>1 else None
   lo=100*st.mean(f['low'] for f in fs);hi=100*st.mean(f['high'] for f in fs);pos=sum(d>0 for d in ds)
   lines.append(f"| {key} | {len(ds)}/5 | {lo:.1f}% → {hi:.1f}% | {st.mean(ds):+.1f} ± {sd if sd is not None else float('nan'):.1f} | {min(ds):+.1f}~{max(ds):+.1f} | {pos}/{len(ds)} |")
   rec=dict(condition=key,metric=metric,n_seeds=len(ds),low_failure_pct=lo,high_failure_pct=hi,delta_mean_pp=st.mean(ds),delta_sd_pp=sd,delta_min_pp=min(ds),delta_max_pp=max(ds),positive_seeds=pos)
   for outcome in ['unknown','wrong']:
    rec[outcome+'_low_pct']=100*st.mean(r['metrics'][metric][outcome]['low'] for r in rs)
    rec[outcome+'_high_pct']=100*st.mean(r['metrics'][metric][outcome]['high'] for r in rs)
   export.append(rec)
  lines+=['']
 lines+=['## 원자료','', 'results/latent_boundary_5seed의 모델별 JSON·점별 CSV·5구간 CSV·그림에 결과를 보존한다. 기존 seed 0 결과는 그대로 재사용했다. 원래 좌표의 유클리드 거리와 제한된 실제 기준 표본에 의존하는 분석이며, 5개 구간이 항상 단조 증가하는지와 양 끝 구간의 차이는 구분해야 한다.']
 if len(rows)==200 and (O/'interpretation.md').exists():
  ix=lines.index('## 밀집 → 희박');lines[ix:ix]=[(O/'interpretation.md').read_text()]
 (B/'잠재경계_5seed_분석.md').write_text('\n'.join(lines)+'\n')
 if export:
  with (O/'summary.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(export[0]));w.writeheader();w.writerows(export)
 print('Completed',len(rows),'/200')
 if len(rows)==200:
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  import numpy as np
  keys=['mnist_diffusion-umap32','mnist_flow-umap32','fashion_diffusion-lat2x8kl','cifar_diffusion-lat4x16kl','cifar_flow-lat4x16kl']
  fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
  for ax,metric in zip(axs,['density','boundary']):
   for i,key in enumerate(keys):
    rs=sorted(groups[key],key=lambda r:r['run'])
    vals=[r['metrics'][metric]['failure']['delta']*100 for r in rs]
    ax.scatter(vals,np.full(5,i)+np.linspace(-.12,.12,5),s=25,color='#2878a0',alpha=.8)
    ax.errorbar(st.mean(vals),i,xerr=st.stdev(vals),fmt='D',color='#d65f35',capsize=4)
   ax.axvline(0,color='gray',linestyle='--');ax.set_title(metric);ax.set_xlabel('Outer/boundary minus inner failure rate (pp)');ax.set_yticks(range(len(keys)),keys);ax.grid(axis='x',alpha=.2)
  axs[0].invert_yaxis();fig.suptitle('Training seeds: dots; mean +/- sample SD: diamonds',fontsize=10);fig.tight_layout()
  fig.savefig(O/'seed_variability.png',dpi=150);plt.close(fig)
