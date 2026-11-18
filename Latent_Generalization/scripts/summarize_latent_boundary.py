import json,csv
from pathlib import Path
B=Path(__file__).resolve().parents[1];O=B/'results/latent_boundary'
rows=[json.loads(p.read_text()) for p in sorted(O.glob('*_online.json'))]
lines=['# Latent 위치와 생성 실패의 관계','',f'완료 {len(rows)}/40조건. 학습 seed 0, 생성 seed 20261016, 조건당 1,000개 생성점.','',
'## 질문과 측정','',
'**같은 클래스의 밀집 영역에서는 정상 생성이 많고, 희박한 외곽 또는 다른 클래스와의 경계에서는 unknown·오분류가 늘어나는가?** 2차원 투영 없이 원래 latent 좌표에서 측정했다.','',
'- 실제 학습 이미지의 latent를 클래스별 100개 기준점으로 사용했다. 같은 클래스 최근접 5개 거리의 평균이 클수록 희박한 영역으로 정의했다. 이는 클래스 중심까지의 반경과 다르며, 분포의 위상적 경계를 정확히 복원한 것은 아니다.',
'- 경계 점수는 d_same / (d_same + d_other). d_other는 각 다른 클래스의 5-NN 평균 거리 중 최솟값이다. 0.5이면 두 클래스와의 거리가 같고, 0.5보다 크면 다른 클래스가 더 가깝다. 고차원 거리·좌표 스케일·표본 크기에 의존하는 진단이다.',
'- 클래스별로 각 점수를 정렬해 5구간으로 나눈 후 합산했다. 구간당 200개(각 클래스 20개)이므로 구간 간 클래스 구성은 동일하다. 5구간은 상대 순위이며 모든 조건의 마지막 구간이 절대적으로 분포 밖이거나 혼합 경계에 있다고 보장하지 않는다.',
'- 정상: 신뢰도 임계 이상이고 목표 클래스 일치. 오분류: 임계 이상이고 목표 클래스 불일치. Unknown: 임계 미만(목표 일치 여부와 무관). 세 그룹은 상호 배타적이다. 임계는 실제 테스트 이미지 신뢰도의 하위 5%이며, 평가 CNN의 판정이지 사람의 이미지 품질 판단은 아니다.',
'- 각 생성 latent를 직접 디코딩해 판정했다. 재인코딩하거나 생성점·이미지를 서로 다른 실행에서 짝짓지 않았다.',
'- Δ는 5구간 실패율 − 1구간 실패율. 95% 구간은 클래스·양 끝 구간별 층화 부트스트랩 2,000회다. 학습 seed·기준점 표본·모델 선택 불확실성은 포함하지 않는다. 다중비교 보정 없는 탐색 분석이므로 구간을 유의성 확정으로 쓰지 않는다.','']
if rows:
 for metric,title in [('density','밀도: 밀집 → 희박'),('boundary','클래스 경계: 잘 분리 → 다른 클래스에 가까움')]:
  positive=sum(r['metrics'][metric]['failure']['delta']>0 for r in rows)
  lines += [f'## {title}','',f'양 끝 구간의 실패율 점추정이 증가한 조건: {positive}/{len(rows)}. 모든 공간에 공통인 법칙이라고 단정하지 않는다.','',
   '| 조건 | 1구간 정상/unknown/오분류 | 5구간 정상/unknown/오분류 | 실패율 Δ (%p) | Δ 95% 구간 | 증가 클래스/10 |','|---|---|---|---:|---|---:|']
  for r in rows:
   m=r['metrics'][metric];f=m['failure'];lo=f"{1-f['low']:.1%}/{m['unknown']['low']:.1%}/{m['wrong']['low']:.1%}";hi=f"{1-f['high']:.1%}/{m['unknown']['high']:.1%}/{m['wrong']['high']:.1%}"
   lines.append(f"| {r['run'].replace('_seed0_online','')} | {lo} | {hi} | {100*f['delta']:+.1f} | [{100*f['ci_low']:+.1f}, {100*f['ci_high']:+.1f}] | {f['positive_classes']} |")
  lines+=['']
 lines+=['## 5구간 전체 곡선 및 점별 데이터','', '각 조건의 그림에는 5구간 모두의 정상·unknown·오분류 비율을 표시했다. 원본 `_points.csv`에는 클래스·신뢰도·밀도·경계 점수·실제 테스트 분포 대비 거리 순위가 있으며, `_bins.csv`에는 구간별 비율이 있다.','']
 for r in rows:lines.append(f"- [{r['run']}](results/latent_boundary/{r['run']}.png)")
(B/'잠재경계_생성실패_분석.md').write_text('\n'.join(lines)+'\n')
print('Report:',len(rows),'conditions')
