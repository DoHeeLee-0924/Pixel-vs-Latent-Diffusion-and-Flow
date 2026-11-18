import csv,json,fcntl
from pathlib import Path
B=Path(__file__).resolve().parents[1];O=B/'results/latent_distribution'
with (O/'summary.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 rows=[json.loads(p.read_text()) for p in sorted(O.glob('*_online.json'))]
 lines=['# 실제·생성 latent 분포 비교','',f'완료 {len(rows)}/40조건. seed 0 TTA 종료 모델, 각 분포 1,000개(클래스별 100개).','',
 '학습 이미지 인코딩을 기준으로 테스트 이미지 인코딩과 디코딩 전 생성 latent를 비교했다. 좌표는 모델이 사용하는 정규화된 원래 latent이며 공간 간 거리를 직접 비교하지 않는다. 실제 기준 표본은 인코딩한 학습 이미지로, 증강 없이 측정했다. UMAP은 transform 경로로 인코딩하며 적합 당시 embedding과 동일하다고 가정하지 않는다.','',
 '각 공간의 목표 도달/미도달 종료 시점 모델을 사용한다. 학습량이 서로 다르므로 이 비교는 종료 시점 진단이며 공간 구조가 차이를 일으켰다는 인과 검증은 아니다.','',
 '## 지표 읽는 법','',
 '- 분산비: 전체 생성 분산 / 학습 기준 분산. 클래스 중심 분리도 포함하므로 이것만으로 클래스 내부 붕괴를 판단하지 않는다.',
 '- 유효 차원: 공분산 참여비 (고유값 합)²/고유값 제곱합. 표본 1,000개이므로 최대 999이며 원래 좌표 개수와 다르다. PCA90은 변동 90%를 설명하는 주성분 수다.',
 '- 반경비: 클래스별 실제 학습 중심에서 생성물까지 평균 거리 / 실제 테스트 평균 거리. 1보다 작으면 중심 가까이에 모인다.',
 '- NN비: 생성→동일 클래스 학습 기준 최근접 거리 / 실제 테스트→학습 기준 최근접 거리. 1보다 크면 실제 데이터 주변에서 더 벗어나는 경향이다.',
 '- 외곽률: 최근접 거리가 실제 테스트 거리의 클래스별 95분위수를 넘는 생성물 비율. 실제 테스트의 비교 기준은 약 5%다.',
 '- 참조점 방문비: 생성물이 최근접점으로 선택한 서로 다른 학습 기준점 비율 / 실제 테스트의 해당 비율. 표준 precision/recall 또는 전체 분포 coverage가 아니며 이 표본의 방문 다양성 진단이다.',
 '- 반경·NN·외곽·방문 지표는 클래스별 계산 후 10개 클래스 평균. 한 생성 seed·한 학습 seed의 탐색 진단이며 유의성 판정이 아니다.','',
 '| 조건 | 차원 | TTA | 분산비 | 유효차원 실제/테스트/생성 | PCA90 실제/생성 | 반경비 | NN비 | 외곽률 | 방문비 |','|---|---:|---|---:|---|---|---:|---:|---:|---:|']
 for r in rows:
  name=r['run'].replace('_seed0_online','')
  lines.append(f"| {name} | {r['dim']} | {r['tta_status']} | {r['variance_ratio']:.2f} | {r['rank_real']:.1f}/{r['rank_test']:.1f}/{r['rank_generated']:.1f} | {r['pca90_real']}/{r['pca90_generated']} | {r['radius_ratio']:.2f} | {r['nn_ratio']:.2f} | {r['outside_test95']:.1%} | {r['ref_hit_ratio']:.2f} |")
 lines+=['','## 좌표와 그림','', '각 조건의 `_axes.csv`에 좌표별 평균·분산, `_classes.csv`에 클래스별 지표, `.npz`에 원본 latent 및 표본 인덱스를 저장했다. 2차원 그림은 실제 학습 latent에만 적합한 PCA 축을 공통 적용했다. 2차원 중첩만으로 고차원 분포 일치를 판단하지 않는다.','']
 for r in rows:
  lines.append(f"- [{r['run']}](figures/latent_distribution/{r['run']}.png)")
 if len(rows)==40:
  by={r['run']:r for r in rows}
  def get(n):return by[n+'_seed0_online']
  u=get('cifar_diffusion-umap32');g=get('cifar_diffusion-gpca1024');a=get('cifar_diffusion-lat4x16kl');bad=get('cifar_diffusion-lat16x8kl');m=get('mnist_diffusion-umap32')
  findings=['## 이번 비교에서 확인한 것','',
   f"- MNIST UMAP(32차원): 변동 90%를 설명하는 PCA 방향은 실제 {m['pca90_real']}개, 생성 {m['pca90_generated']}개다. 분산비 {m['variance_ratio']:.2f}, 클래스 반경비 {m['radius_ratio']:.2f}로 주요 분포 구조는 비슷하되 생성물이 약간 중심에 모인다.",
   f"- CIFAR AE: 성공한 4×16×16 확산의 분산비/반경비는 {a['variance_ratio']:.2f}/{a['radius_ratio']:.2f}, 미도달한 16×8×8은 {bad['variance_ratio']:.2f}/{bad['radius_ratio']:.2f}다. 후자에서 더 큰 수축이 관찰되지만 학습량 차이를 통제한 인과 비교는 아니다.",
   f"- CIFAR 전역 PCA(1,024차원): 생성 분산은 실제의 {g['variance_ratio']:.1%}지만 유효 차원은 실제 {g['rank_real']:.1f}, 생성 {g['rank_generated']:.1f}다. 몇 개 방향으로의 차원 붕괴가 아니라 전체 퍼짐 감소가 관찰된다. 이 지표만으로 낮은 생성 정확도의 원인을 설명할 수 없다.",
   f"- CIFAR UMAP: 확산의 반경비 {u['radius_ratio']:.2f}, NN비 {u['nn_ratio']:.2f}, 외곽률 {u['outside_test95']:.1%}로 여기서 측정한 실제·생성 latent 기하 통계는 가깝다. 그러나 TTA 종료 이미지 정확도는 {u['tta_accuracy']:.2%}였다(별도 10,000장 평가). latent 통계가 비슷하다는 것과 디코딩된 이미지가 좋은 것은 다르다. 분포 동일성이나 압축만이 원인이라는 결론은 이 분석으로 확정할 수 없다.",'']
  lines[4:4]=findings
 (B/'잠재분포_비교.md').write_text('\n'.join(lines)+'\n')
 if rows:
  with (O/'summary.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
