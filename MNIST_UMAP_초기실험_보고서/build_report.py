from pathlib import Path
import json, hashlib, base64, html, io, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from weasyprint import HTML

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
SRC=ROOT/'MNIST_UMAP_초기실험_모음'
D=SRC/'04_결과표'
(OUT/'figures').mkdir(exist_ok=True)
(OUT/'tables').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10,'figure.dpi':150})
def read(n):return pd.read_csv(D/n)
c=read('generalization_repeated_results.csv')
g=read('Center_DDPM_Generalized_100k_v2_merged_results.csv')
e=read('generalized_center_guidance_results.csv')
pair=read('paired_tests_fixed_lambda_vs_rf.csv')
# Verify independent experiment grids, prevent accidental worker-file double counting.
assert len(c)==400 and len(g)==350
assert not c.duplicated(['model','ratio','seed','final_effective_lambda']).any()
assert not g.duplicated(['model','ratio','seed','final_lambda']).any()
assert set(c.seed)==set(g.seed)=={0,42,100,777,2026}
assert c.groupby(['model','ratio','final_effective_lambda']).size().eq(5).all()
assert g.groupby(['model','ratio','final_lambda']).size().eq(5).all()
assert np.allclose(g.accuracy+g.wrong_rate+g.unknown_rate,100)
# Verify source summaries against raw observations.
gs=g.groupby(['model','ratio','final_lambda']).agg(accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),unknown=('unknown_rate','mean'),cluster=('in_target_cluster_rate','mean'),tortuosity=('mean_tortuosity','mean')).reset_index()
old=read('Center_DDPM_Generalized_100k_v2_summary.csv')
chk=gs.merge(old,on=['model','ratio','final_lambda'])
assert len(chk)==70 and np.allclose(chk.accuracy_mean_x,chk.accuracy_mean_y)
for row in pair.itertuples():
 a=c[(c.ratio==row.ratio)&(c.model=='DDPM_Center')&(c.final_effective_lambda==2)].sort_values('seed')
 b=c[(c.ratio==row.ratio)&(c.model=='RF_NoCenter')].sort_values('seed')
 assert np.isclose(stats.ttest_rel(a.accuracy,b.accuracy).pvalue,row.paired_t_p)
parts=pd.concat([read('Center_DDPM_Generalized_100k_v2_results.csv')]+[read(f'Center_DDPM_Generalized_100k_v2_p{i}_results.csv') for i in [1,2,3]],ignore_index=True)
keys=['model','ratio','seed','final_lambda']
merged_check=g.merge(parts,on=keys,suffixes=('_merged','_parts'),validate='one_to_one')
assert len(merged_check)==350 and np.allclose(merged_check.accuracy_merged,merged_check.accuracy_parts)

# Extract original notebook outputs (no model re-execution).
nbpath=SRC/'01_UMAP_DDPM_RF/2026.06.10.ipynb'
nb=json.loads(nbpath.read_text())
for ci in [23,41,45,48,50]:
 text='\n'.join(''.join(o.get('text',o.get('data',{}).get('text/plain',[]))) for o in nb['cells'][ci].get('outputs',[]))
 (OUT/'tables'/f'early_cell_{ci+1}_output.txt').write_text(text)
for ci,name in [(27,'early_umap_original'),(30,'early_prior_original')]:
 for o in nb['cells'][ci].get('outputs',[]):
  b=o.get('data',{}).get('image/png')
  if b:
   (OUT/'figures'/f'{name}.png').write_bytes(base64.b64decode(''.join(b)));break

# Newly plotted figures use raw CSV, SD across five seeds.
fig,ax=plt.subplots(figsize=(8,4.3))
for model,lam,label in [('DDPM_Center',2,'DDPM Center Loss λ=2'),('RF_NoCenter',0,'RF NoCenter')]:
 s=c[(c.model==model)&(c.final_effective_lambda==lam)].groupby('ratio').accuracy.agg(['mean','std'])
 ax.errorbar(s.index*100,s['mean'],yerr=s['std'],marker='o',capsize=3,label=label)
ax.set(xlabel='생성모델 학습 데이터 비율 (%)',ylabel='분류 argmax 정확도 (%)',title='Center Loss 반복 실험: 평균 ± seed 표준편차')
ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/'figures/center_ratio.png');plt.close(fig)
full=gs[gs.ratio==1].copy();guided=full[full.model=='DDPM_CenterGuided'].sort_values('final_lambda')
fig,axs=plt.subplots(1,2,figsize=(10,4))
axs[0].errorbar(guided.final_lambda,guided.accuracy_mean,yerr=guided.accuracy_std,marker='o',capsize=3,label='CenterGuided')
axs[1].plot(guided.final_lambda,guided.tortuosity,'o-',label='CenterGuided')
for model,label,col in [('DDPM_NoCenter','DDPM NoCenter','#c44e52'),('RF_NoCenter','RF NoCenter','#55a868')]:
 r=full[full.model==model].iloc[0]
 axs[0].axhline(r.accuracy_mean,label=label,color=col,ls='--');axs[1].axhline(r.tortuosity,label=label,color=col,ls='--')
for ax in axs:ax.set_xlabel('최종 λ');ax.grid(alpha=.2);ax.legend(fontsize=8)
axs[0].set_ylabel('threshold 0.80 적용 정확도 (%)');axs[1].set_ylabel('경로 굴곡도')
fig.suptitle('100k v2, 전체 데이터, 5 seeds');fig.tight_layout();fig.savefig(OUT/'figures/guidance_tradeoff.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.3))
for model,lam,label in [('DDPM_CenterGuided',6,'CenterGuided λ=6'),('DDPM_NoCenter',0,'DDPM NoCenter'),('RF_NoCenter',0,'RF NoCenter')]:
 s=g[(g.model==model)&(g.final_lambda==lam)].groupby('ratio').accuracy.agg(['mean','std'])
 ax.errorbar(s.index*100,s['mean'],yerr=s['std'],marker='o',capsize=3,label=label)
ax.set(xlabel='생성모델 학습 데이터 비율 (%)',ylabel='threshold 0.80 적용 정확도 (%)',title='100k v2 데이터 비율별 비교: 평균 ± seed 표준편차')
ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/'figures/guidance_ratio.png');plt.close(fig)

md=[];ht=[]
def title(s):md.append('# '+s);ht.append('<h1>'+html.escape(s)+'</h1>')
def head(s):md.append('\n## '+s);ht.append('<h2>'+html.escape(s)+'</h2>')
def para(s):md.append(s);ht.append('<p>'+html.escape(s)+'</p>')
def table(headers,rows,name=None):
 rows=[[str(v) for v in r] for r in rows]
 md.append('| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(r)+' |' for r in rows))
 ht.append('<table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>')
 if name:pd.DataFrame(rows,columns=headers).to_csv(OUT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig')
def figure(name,caption):
 md.append(f'![{caption}](figures/{name}.png)\n\n{caption}');ht.append(f'<figure><img src="figures/{name}.png"><figcaption>{html.escape(caption)}</figcaption></figure>')
def code(s):md.append('```text\n'+s+'\n```');ht.append('<pre>'+html.escape(s)+'</pre>')

title('MNIST 손글씨 UMAP 생성 실험 상세 보고서')
para('UMAP + DDPM/Rectified Flow → Center Loss → Center Guidance의 연구 흐름과 저장 결과 재분석')
para('작성일: 2026-10-30 | 대상: Fashion-MNIST·CIFAR-10 확장 이전 MNIST 연구 계보 | 방식: 기존 코드·노트북 출력·CSV 분석. 모델 재학습 및 재평가 없음.')
head('1. 핵심 결과와 해석')
para('이 연구는 MNIST 이미지를 UMAP 2차원 좌표로 옮긴 뒤, 그 공간에서 조건부 DDPM과 Rectified Flow(RF)를 학습하고 역변환하여 숫자 이미지를 만드는 실험이다. 2차원 공간에서는 생성 위치와 이동 경로를 직접 볼 수 있으므로, 생성 실패가 목표 군집 밖으로의 이동과 관련되는지 분석하고 중심 유도 손실을 설계할 수 있었다.')
para('6월 10일 노트북에는 초기 DDPM-UMAP 81.40%, RF-UMAP 88.80%의 저장 출력이 있다. 이후 Center Loss 반복 실험에서는 전체 데이터·λ=2에서 DDPM 86.78%, RF 88.28%였고, 대응 검정으로 차이를 확정하지 못했다. 반면 별도의 100k v2 Center Guidance 실험에서는 전체 데이터·λ=6에서 guided DDPM 87.62%, unguided DDPM 67.20%, RF 81.98%로 기록되었다.')
para('이 숫자들을 하나의 성능 향상 연속선으로 연결해서는 안 된다. Center Loss CSV의 정확도는 분류기 argmax, Center Guidance CSV의 정확도는 confidence 0.80 미만을 unknown으로 분리한 값이다. 평가 규약과 기준 모델도 다르다. 지지되는 결론은 각 실험 내부에서 중심 유도가 DDPM의 군집 도달과 일부 정확도 지표를 개선했다는 것이며, 이미지 다양성·분포 재현·픽셀 대비 속도 우위까지 입증한 것은 아니다.')
head('2. 자료 범위와 출처 관리')
table(['자료','내용','보고서에서의 용도'],[
 ['S1: 2026.06.10.ipynb','초기 UMAP/DDPM/RF 코드와 저장 출력','초기 동작·관찰·시각화'],
 ['S2: 2026.07.16_final report.ipynb','Center Loss 코드 및 결과 정리','손실·평가 정의'],
 ['S3: generalization_repeated_results.csv','400행, 10비율 × 5 seeds × 8조건','Center Loss 주 수치'],
 ['S4: paired_tests_fixed_lambda_vs_rf.csv','λ=2 고정 대응 검정, 10행','통계 해석'],
 ['S5: generalized_center_guidance_results.csv','초기 guidance 21행, seed 0','실패 기록'],
 ['S6: Center_DDPM_Generalized_100k_v2_merged_results.csv','350행, 10비율 × 5 seeds × 7조건','Center Guidance 주 수치'],
 ['S7: run_long_center_ddpm_generalized_v2.py','학습·평가·샘플러 구현','조건 및 해석 검증']])
para('자료 모음은 2026-10-30 시점에 존재한 파일의 사본이다. 4~7월 파일명은 연구 계보를 나타내며 그 날짜에 고정된 실행 스냅샷을 보장하지 않는다. 8월의 반복·병합 결과와 이후 수정본이 포함된다. 따라서 본문에서 “초기”는 연구 단계, “반복 실험”과 “100k v2”는 별도 결과 집합을 뜻한다. 과거 코드의 모든 버전을 실행해 재현하지는 않았다.')
para('S6는 본체 245행과 p1·p2·p3 각 35행을 합친 350행과 조건별 정확도가 일치함을 확인했다. 작업별 파일과 merged 파일을 다시 합치면 중복 계수가 되므로, 본문 집계는 merged 파일 하나만 사용했다. S3도 r01/r05/r10 사본을 더하지 않았다.')
head('3. 연구 질문과 단계별 발전')
table(['단계','질문','접근','주의점'],[
 ['UMAP 기반 생성','2차원 좌표에서 숫자를 생성할 수 있는가?','동일 UMAP에서 DDPM·RF 학습, 역변환·CNN 판정','2D 군집이 잘 보여도 복원 품질은 별도 문제'],
 ['경로·착지 분석','왜 5·8·9 등의 생성이 실패하는가?','군집 중심 거리, 도달률, 굴곡도, unknown 분석','군집 안에 있다는 사실이 숫자 정확성을 보장하지 않음'],
 ['Center Loss','예측한 원래 좌표를 중심으로 유도하면 개선되는가?','DDPM 노이즈 손실에 중심 MSE 추가','RF에는 같은 손실을 주지 않은 비교'],
 ['Center Guidance','군집 크기를 고려한 유도가 일반화되는가?','반경 정규화, λ·데이터 비율·seed 반복','여기서 일반화는 MNIST 내부 데이터량 변화']])
head('4. 데이터와 전체 처리 과정')
code('MNIST 28×28 이미지 → 784차원 벡터 → UMAP 2차원\n→ 좌표별 평균·표준편차 정규화 → 클래스 조건부 DDPM 또는 RF\n→ 생성 좌표 역정규화 → UMAP inverse_transform → 28×28 복원\n→ CNN 판정 + 잠재 좌표/경로 평가')
table(['항목','확인된 설정'],[
 ['데이터','MNIST train 60,000장 / test 10,000장, 숫자 0~9'],
 ['UMAP 입력','ToTensor로 얻은 [0,1] 이미지의 784차원 펼침'],
 ['UMAP','n_components=2, n_neighbors=15, min_dist=0.1, metric=euclidean, random_state=42'],
 ['학습 방식','fit_transform(X_train); 라벨을 fit에 전달하지 않음'],
 ['테스트 좌표','학습된 UMAP의 transform(X_test)'],
 ['좌표 정규화','z_w=(z−학습 평균)/(학습 표준편차+1e-6), 좌표별 적용'],
 ['복원','inverse_transform → [0,1] clip → 28×28 reshape'],
 ['후속 평가','복원 이미지를 분류기에 입력; 잠재 좌표에서는 군집과 경로 계산']])
para('784→2는 좌표 수 기준 392배 축소이다. 이는 정보가 손실 없이 392배 압축된다거나 학습 시간이 392배 줄었다는 의미가 아니다. 초기 구현은 별도 신경망 디코더 대신 UMAP inverse_transform을 호출한다. 이를 이후 GPU 근사 디코더 실험과 구분해야 한다. S1의 저장 출력에는 UMAP 준비 시간이 약 95.05초로 표시되지만, 이 단일 기록만으로 전체 처리 비용을 일반화할 수 없다.')
para('데이터 비율 실험은 전체 학습셋으로 만든 UMAP 좌표를 먼저 준비한 뒤 생성모델의 학습 좌표를 클래스별로 일부 선택한다. 따라서 10% 조건도 표현학습 단계에서는 전체 60,000장에 접근한다. “전체 파이프라인을 6,000장만으로 학습했다”는 해석은 성립하지 않는다. 클래스별 반올림·내림 때문에 실제 n_train은 예를 들어 10%에서 5,996장처럼 비율×60,000과 약간 다르다.')
head('5. 모델과 학습 목적함수')
para('주요 UMAP 생성기는 클래스와 시간 조건을 사용하는 CondMLP이다. 잠재 입력은 2차원, 시간/클래스 임베딩 차원은 128, 은닉 폭은 512이며 두 은닉층 뒤에 2차원 출력을 낸다. 학습기는 AdamW(lr=2e-4, weight_decay=1e-4), batch=256, gradient norm clipping=1.0을 사용한다. 이 설정은 읽은 핵심 코드 기준이며 모든 과거 노트북 버전의 일치까지 보장하는 것은 아니다.')
code('DDPM: z_t = √ᾱ_t · z_0 + √(1−ᾱ_t) · ε\nL_noise = mean((ε_θ(z_t,t,y) − ε)²)\n예측 원좌표: ẑ_0 = (z_t − √(1−ᾱ_t)·ε_θ) / √ᾱ_t\n\nRF: z_t=(1−t)·n+t·z_data,  n~N(0,I)\nL_RF = mean((v_θ(z_t,t,y) − (z_data−n))²)')
para('당시 DDPM은 ε 예측과 cosine noise schedule을 사용하고 생성은 결정론적 DDIM으로 수행한다. 이후 프로젝트의 v 예측·확률적 DDPM 설정을 이 실험에 소급하지 않았다. RF는 noise와 data 사이의 직선 보간에서 속도를 학습하고 Heun 적분으로 생성한다.')
table(['항목','코드에 표시된 값','실제 의미'],[
 ['DDIM steps','150','샘플러 loop가 len(idx)−1회이므로 모델 호출 149회'],
 ['RF nfe','80','Heun 80구간, 구간당 모델 2회 → 호출 160회'],
 ['DDPM EMA','0.999','이동평균 가중치 사용'],
 ['RF EMA','해당 train 함수에 없음','같은 EMA 조건 비교로 해석할 수 없음'],
 ['max_steps','100,000','실험 결과에 기록된 최대 step 설정; 실제 수행 기록 전체를 뜻하지 않음']])
para('100k v2의 RF와 DDPM은 비슷한 규모의 샘플러 호출 수를 사용하지만 정확히 같지는 않다. CSV의 rf_nfe=80을 곧바로 80번의 모델 호출이라고 보고 속도를 비교하면 잘못된 결론을 낼 수 있다. 기존 체크포인트 로드나 목표 정확도에 의한 조기 종료 경로도 있으므로 max_steps 열만으로 모든 run의 실제 수행 step을 증명할 수 없다.')
head('6. Center Loss와 Center Guidance의 차이')
code('Center Loss: L = L_noise + λ(s) · mean((ẑ_0 − c_y)²)\nCenter Guidance(radius_norm):\nL = L_noise + λ(s) · mean_samples((‖ẑ_0 − c_y‖ / r_y)²)')
para('c_y는 목표 숫자의 잠재 중심이며 r_y는 해당 클래스의 중심 거리 90% 분위수 반경이다. 기존 Center Loss는 좌표 오차의 MSE, radius_norm은 클래스 반경으로 나눈 거리 제곱을 사용한다. 같은 λ 숫자라도 손실 단위와 크기가 다르므로 두 계열의 λ를 직접 동일시할 수 없다.')
para('이 코드의 “Center Guidance”는 생성 도중 별도의 classifier gradient를 더하는 방식이 아니라, 학습 손실에 중심 유도항을 넣는 방식이다. 생성 함수 자체는 기존 DDIM을 사용한다. 이는 이름만 보고 sampling-time guidance 또는 classifier-free guidance로 해석하기 쉬운 부분이다.')
table(['학습 진행률','100k v2의 λ(s)'],[
 ['0~40% 미만','0'],['40~60% 미만','0 → 최종 λ의 20%로 cosine 증가'],['60~90% 미만','최종 λ의 20% 유지'],['90% 이후','최종 λ로 증가']])
para('예를 들어 최종 λ=6은 중간 구간에서 1.2, 마지막 10%에서 6이다. 중심으로 당기는 힘은 목표 군집 도달을 돕지만, 같은 숫자 안의 다양한 필체를 좁힐 수도 있다. 이 가능성은 본 결과의 정확도·군집 도달률만으로 검증되지 않는다.')
head('7. 평가 지표와 서로 다른 정확도의 정의')
table(['지표','정의 또는 계산','해석 범위'],[
 ['Center Loss CSV accuracy','11출력 분류기의 argmax가 목표 숫자와 일치한 비율','별도 0.80 threshold를 적용하지 않음'],
 ['Guidance accuracy','숫자 0~9 확률 중 최댓값 ≥0.80이고 목표 숫자와 일치','unknown을 분모에서 제외하지 않음'],
 ['unknown_rate','숫자 0~9 중 최대 확률 <0.80','판정 유보 비율'],
 ['wrong_rate','unknown이 아니며 목표 이외 숫자로 판정','accuracy+wrong+unknown=100%'],
 ['in_target_cluster_rate','생성 잠재 좌표가 목표 중심의 반경 내에 존재','잠재 공간 위치 기준, 이미지 정확도와 다름'],
 ['mean_path_length','저장한 경로 점 사이 거리의 합','샘플러·경로 저장 간격의 영향'],
 ['mean_tortuosity','경로 길이 / 시작점과 끝점의 직선거리','1에 가까울수록 곧음'],
 ['mean_final_to_target','경로 마지막 점과 목표 중심 사이 거리','작다고 분포 전체를 잘 덮는 것은 아님']])
para('S1의 최종 정확도 출력과 S1 후반의 클래스별 correct/wrong/unknown 분석도 서로 다른 평가 호출이다. 표본수와 threshold가 다른 결과를 같은 값으로 취급하지 않는다. Guidance 코드의 원공간 반경은 정규화 공간 반경에 두 좌표 표준편차의 평균을 곱한 근사값이다. 좌표별 스케일이 다를 때 정확한 타원 변환과 일치하지 않아 도달률의 기하학적 해석에도 제한이 있다.')
head('8. 초기 UMAP 생성 결과와 실패 위치')
table(['S1 저장 결과','DDPM','RF'],[['최종 argmax 정확도','81.40%','88.80%'],['후반 경로 분석 평균 길이','14.97','8.58'],['후반 경로 분석 평균 굴곡도','2.44','1.05'],['후반 경로 분석 목표 반경 도달률','74.3%','87.8%']],'early_summary')
para('출처: S1, 노트북 셀 24와 49(1부터 시작하는 번호)의 저장 출력. 초기 최종 정확도 호출은 숫자별 50장(총 500장), DDIM steps=50, RF Heun nfe=40이다. 100k v2의 150/80 설정과 구분해야 한다. 모델을 이번에 재실행한 값이 아니며 두 출력은 같은 평가 샘플 묶음이 아니다. RF의 경로가 훨씬 곧고 목표 군집 도달률도 높다는 관찰이 이후 중심 유도 실험의 동기가 된다.')
table(['숫자','DDPM correct / unknown (%)','RF correct / unknown (%)'],[['5','75.2 / 15.2','75.2 / 19.0'],['8','71.0 / 17.6','75.8 / 14.8'],['9','73.0 / 19.6','75.6 / 20.8']],'early_hard_digits')
para('출처: S1 셀 51 저장 출력, 숫자별 각 500장, confidence threshold=0.80. 5·8·9에서 unknown이 두드러진다. 예를 들어 RF 숫자 9의 목표 반경 도달률은 92.2%인데 correct는 75.6%이다. 군집 안에 들어가는 것과 역변환 이미지가 정확한 숫자로 판정되는 것은 다르다는 직접적인 사례다.')
figure('early_umap_original','그림 1. S1 셀 28의 첫 번째 저장 그림을 그대로 추출한 초기 시각화. 당시 출력이며 새 실험 결과가 아니다.')
head('9. Center Loss 반복 실험: 데이터 비율과 λ')
para('S3는 DDPM Center Loss λ={1.0,1.2,1.4,1.5,1.6,1.8,2.0}과 RF NoCenter를 데이터 비율 10~100%, seed={0,42,100,777,2026}에서 비교한 400행이다. 각 조건에 5개 seed가 있고 중복 키가 없음을 확인했다. 비율별 최적 λ를 사후 선택하면 낙관 편향이 생기므로 아래 주 표는 기존 대응검정 파일과 같은 λ=2를 고정한다. 이것이 사전에 등록된 선택이었다고 단정하지 않는다.')
rows=[]
for ratio in sorted(c.ratio.unique(),reverse=True):
 a=c[(c.ratio==ratio)&(c.model=='DDPM_Center')&(c.final_effective_lambda==2)].accuracy
 b=c[(c.ratio==ratio)&(c.model=='RF_NoCenter')].accuracy
 r=pair[pair.ratio==ratio].iloc[0]
 rows.append([f'{ratio*100:.0f}',f'{a.mean():.2f} ± {a.std():.2f}',f'{b.mean():.2f} ± {b.std():.2f}',f'{a.mean()-b.mean():+.2f}',f'{r.paired_t_p_holm:.3f}'])
table(['비율 (%)','DDPM λ=2 (%)','RF (%)','DDPM−RF (%p)','Holm 보정 p'],rows,'center_fixed_lambda')
figure('center_ratio','그림 2. S3로 다시 그린 비율별 정확도. 오차막대는 5개 seed의 표준편차이며 신뢰구간이 아니다.')
para('전체 데이터에서는 DDPM 86.78±1.82%, RF 88.28±0.87%이며, 대응 차이는 −1.50%p이다. 원본 대응검정의 차이 95% 신뢰구간은 [−4.50, +1.50]%p, 보정 전 p=0.237이다. 30% 조건의 보정 전 p≈0.0437은 10개 비율의 Holm 보정 뒤 p≈0.437이 된다. 모든 비율에서 보정 p>0.05라는 결과는 유의한 차이를 검출하지 못했다는 뜻이며 동등성 입증이 아니다.')
para('10% 데이터에서도 수치가 크게 나빠지지 않았지만, 전체 데이터로 준비한 UMAP과 고정 100k step이라는 조건을 고려해야 한다. 데이터가 줄면 같은 step 동안 표본을 더 자주 반복해 보게 된다. 따라서 이 결과를 원본 데이터 수집량 90% 절감 또는 과적합 부재의 증거로 바로 사용하기 어렵다.')
head('10. 초기 Center Guidance 실패 기록')
rows=[]
for r in e[e.ratio==1].itertuples():rows.append([r.model,f'{r.final_lambda:g}',f'{r.accuracy:.1f}',f'{r.unknown_rate:.1f}',f'{r.mean_tortuosity:.3f}'])
table(['모델','λ','정확도 (%)','unknown (%)','굴곡도'],rows,'early_guidance_failure')
para('출처: S5, 전체 데이터, seed 0. λ를 0.2에서 6으로 높였을 때 정확도는 24.5%에서 8.0%로 내려간다. 경로 굴곡도는 약 1.1~1.4로 낮지만 숫자 생성은 실패했다. “경로가 곧다 → 생성 품질이 높다”라는 인과 주장이 성립하지 않는 사례다. 이 CSV에는 실제 학습 step·샘플러 조건 열이 충분하지 않아 100k v2와 동일 조건의 전후 비교로 취급하지 않는다. 실패 원인을 한 가지로 확정하려면 당시 체크포인트와 실행 로그 추가 검증이 필요하다.')
head('11. 100k v2 Center Guidance 결과')
para('S6의 350행은 비율 10개 × seed 5개 × 조건 7개로 구성된다. 조건 7개는 DDPM NoCenter, RF NoCenter, 그리고 guided DDPM의 λ={0.2,1,2,4,6}이다. 아래 표는 전체 데이터만 선택하고 seed별 수치를 집계했다. 평균±표준편차를 사용하며 서로 다른 λ를 하나로 섞어 “guided 모델 평균”을 만들지 않았다.')
rows=[]
for model,lam in [('DDPM_NoCenter',0),('RF_NoCenter',0)]+[('DDPM_CenterGuided',x) for x in [.2,1,2,4,6]]:
 r=full[(full.model==model)&(full.final_lambda==lam)].iloc[0]
 rows.append([model.replace('DDPM_CenterGuided','DDPM Guided'),f'{lam:g}',f'{r.accuracy_mean:.2f} ± {r.accuracy_std:.2f}',f'{r.unknown:.2f}',f'{r.cluster:.2f}',f'{r.tortuosity:.3f}'])
table(['모델','λ','정확도 (%)','unknown (%)','군집 도달 (%)','굴곡도'],rows,'guidance_full_data')
figure('guidance_tradeoff','그림 3. S6의 전체 데이터 조건. 정확도 오차막대는 seed 표준편차, 굴곡도는 seed 평균.')
para('λ=6에서 unguided DDPM 대비 정확도는 +20.42%p, unknown은 −5.04%p, 군집 도달률은 +27.98%p이다. 굴곡도는 2.778에서 1.211로 감소한다. 같은 평가 규약의 RF 대비 정확도는 +5.64%p이지만, RF 굴곡도 1.050보다 여전히 크다. λ=4의 정확도 87.42%와 λ=6의 87.62% 차이는 평균 0.20%p에 불과하고 λ=6의 표준편차가 더 크므로 λ=6을 유일한 최적값으로 확정할 근거는 약하다.')
figure('guidance_ratio','그림 4. S6의 비율별 정확도. λ=6은 고정 예시이며 사전 등록된 최적 설정을 의미하지 않는다.')
para('위 비교는 데이터셋 내부에서 중심 유도의 효과를 읽는 데 적합하다. 하지만 같은 분류기가 선호하는 전형적인 숫자로 생성 분포를 좁히는 경우에도 accuracy는 오를 수 있다. 본 결과에는 FID·coverage·recall·필체 다양성 또는 실제 표본과의 분포 거리 평가가 함께 포함되어 있지 않아, 전체 분포 품질의 우위를 주장하지 않는다.')
head('12. 결과를 연결해서 읽는 방법')
table(['관찰','근거 있는 해석','이 자료만으로 어려운 주장'],[
 ['RF의 초기 경로가 곧음','선택된 잠재 공간·샘플러에서 경로 굴곡도가 낮음','모든 생성 과제에서 RF가 우월함'],
 ['Center Loss와 RF의 유의차 미검출','5 seeds·고정 λ에서 차이를 확정하지 못함','두 방법이 통계적으로 동등함'],
 ['Guidance가 DDPM 정확도를 개선','100k v2 내부 비교에서 correct와 군집 도달 증가','다양성까지 포함한 이미지 품질 우위'],
 ['낮은 학습 비율에서도 정확도 유지','고정 UMAP·고정 step 조건에서 생성기 견고성 관찰','UMAP까지 작은 데이터로 학습 가능'],
 ['UMAP 2차원에서 생성 가능','MNIST의 특정 표현·분류 기준에서 실현 가능','픽셀 공간 대비 총비용 우위 또는 타 데이터 일반화']])
head('13. 한계와 재현 시 확인할 항목')
para('첫째, 저장된 노트북 출력은 코드의 현재 상태와 같은 실행에서 나온 것인지 완전히 확인되지 않았다. 초기 81.40/88.80%는 역사적 관찰로, 400행과 350행 CSV 집계는 현재 보존된 반복 결과로 분리했다. 날짜 이름만으로 버전 순서나 성능 개선 원인을 단정하지 않는다.')
para('둘째, 복원과 생성이 섞여 있다. 생성기가 잠재 좌표를 잘 만들더라도 inverse_transform이 필체를 손상시킬 수 있고, 반대로 클래스 중심으로 모이면 분류 정확도는 좋아져도 다양성은 낮아질 수 있다. 실제 이미지, 실제 이미지의 UMAP 복원, 생성 이미지의 세 집합을 같은 규약으로 평가하는 추가 대조군이 필요하다. 복원 정확도는 유용한 기준선이지만 생성 정확도의 수학적인 절대 상한은 아니다.')
para('셋째, 학습량·샘플러·EMA가 완전히 대칭적이지 않다. DDIM의 149회 호출과 Heun의 160회 호출을 구분해야 하고, RF 학습에는 DDPM과 같은 EMA가 없다. 기록된 max_steps와 실제 종료 step도 구분해야 한다. 본 보고서는 총 학습시간이나 생성시간의 배수를 계산하지 않는다.')
para('넷째, 중심 및 반경으로 표현한 군집은 복잡한 분포를 단순화한다. 실제 숫자 군집이 여러 갈래이거나 비구형이면 중심 방향으로 당기는 것이 희귀 필체를 제거할 수 있다. 경로 길이는 저장 간격에 의존하고, 표준편차 평균으로 반경을 역변환한 계산은 기하학적 근사다.')
para('다섯째, 5개 seed는 제한된 반복이다. λ와 데이터 비율을 여러 개 비교한 뒤 가장 좋은 값만 보고하면 선택 편향이 생긴다. 본문은 Center Loss에서 기존 λ=2 고정 비교와 Holm 보정 결과를 사용했고, guidance의 λ 스윕은 기술통계로 제시했다. 새 유의성 주장을 만들지 않았다.')
para('여섯째, 당시 스크립트 일부는 현재 deprecated 아카이브에 있다. 프로젝트의 후속 해석은 수정되었으나, 이 보고서는 그 이후 Fashion/CIFAR 결과를 초기 MNIST 성능의 증거에 섞지 않았다. 과거 실험의 기여는 위치·경로 분석과 중심 유도 가설의 검증 과정으로 읽는 것이 적절하다.')
head('14. 재현 가능한 후속 검증 설계')
para('같은 MNIST 질문을 다시 검증한다면, 먼저 train/validation/test 분리와 분류기·UMAP 캐시 버전을 고정해야 한다. 데이터 비율 감소를 생성기만의 실험과 UMAP까지 다시 학습하는 실험으로 나누면, 관찰된 데이터 효율이 어느 단계에서 나오는지 분리할 수 있다.')
para('모델 비교에서는 동일한 평가 샘플 수, 동일한 실제 모델 호출 예산, EMA 적용 여부, 종료 step과 GPU 시간 기록을 맞춘다. λ 선택은 validation에서 하고 test 결과는 한 번 평가한다. 생성 정확도와 unknown 외에 클래스 내부 다양성 및 실제 데이터 분포의 coverage를 함께 기록한다. 이 절은 후속 실험 제안이며 이미 수행한 결과가 아니다.')
head('15. 결론')
para('초기 MNIST UMAP 연구는 이미지 생성 과정을 2차원 좌표와 경로로 관찰할 수 있게 했고, DDPM의 목표 군집 이탈과 중심 유도의 효과를 실험적으로 추적했다. Center Loss 반복 결과에서는 RF와의 차이를 확정하지 못했으며, 100k v2의 radius-normalized guidance에서는 unguided DDPM 대비 명확한 평균 정확도 개선을 기록했다. 동시에 초기 guidance 실패와 군집 도달률·이미지 정확도의 불일치는 경로를 곧게 하거나 중심에 모으는 것만으로 좋은 생성 분포가 보장되지 않음을 보여준다.')
para('따라서 이 연구의 보고 가능한 성과는 “MNIST UMAP 공간에서 생성 경로를 분석하고, 조건별 중심 유도가 분류 및 군집 지표에 미치는 영향을 확인했다”이다. 픽셀 대비 우월성, 다양성 보존, 타 데이터 일반화는 별도 대조 실험의 대상이다.')
head('부록 A. 파일 위치와 수치 추적')
for label,path in [('S1','01_UMAP_DDPM_RF/2026.06.10.ipynb'),('S2','02_Center_Loss/2026.07.16_final report.ipynb'),('S3','04_결과표/generalization_repeated_results.csv'),('S4','04_결과표/paired_tests_fixed_lambda_vs_rf.csv'),('S5','04_결과표/generalized_center_guidance_results.csv'),('S6','04_결과표/Center_DDPM_Generalized_100k_v2_merged_results.csv'),('S7','06_당시실행코드_참고/run_long_center_ddpm_generalized_v2.py')]:
 para(label+': MNIST_UMAP_초기실험_모음/'+path)
para('본문 새 그림은 figures/, 표는 tables/에 저장했다. early_cell_*_output.txt는 초기 노트북에서 직접 추출한 텍스트다. build_report.py는 원본 CSV 검증·집계·그림·문서를 생성하며 학습을 호출하지 않는다. audit.json에는 입력 파일 해시와 검증 결과를 기록했다. 표의 ±는 별도 표시가 없으면 seed 간 표준편차다.')

# Correct explicit numeric prose against recomputed data rather than trusting transcription.
rf_sd=c[(c.ratio==1)&(c.model=='RF_NoCenter')].accuracy.std()
md=[x.replace('RF 88.28±0.87%',f'RF 88.28±{rf_sd:.2f}%') for x in md]
ht=[x.replace('RF 88.28±0.87%',f'RF 88.28±{rf_sd:.2f}%') for x in ht]
(OUT/'MNIST_UMAP_상세보고서.md').write_text('\n\n'.join(md))
css='''@page {size:A4;margin:18mm 15mm 19mm;@bottom-center {content:"MNIST UMAP 연구 보고서 · " counter(page);font-size:9pt;color:#64748b}} body{font-family:"Noto Sans CJK KR",sans-serif;font-size:10pt;line-height:1.65;color:#172033} h1{font-size:25pt;line-height:1.4;color:#153755;margin:10mm 0 7mm} h2{font-size:15pt;color:#153755;border-bottom:1px solid #9eb1c1;padding-bottom:2mm;margin-top:8mm;break-after:avoid} p{margin:3mm 0;text-align:justify} table{border-collapse:collapse;width:100%;font-size:8.3pt;margin:4mm 0;table-layout:auto} th{background:#e9eff5;text-align:left} td,th{border:1px solid #bdcbd7;padding:2mm;overflow-wrap:anywhere} tr{break-inside:avoid} thead{display:table-header-group} figure{margin:5mm 0;break-inside:avoid} img{width:100%;max-height:180mm;object-fit:contain} figcaption{font-size:8.5pt;color:#526173} pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f9;padding:4mm;font-family:"Noto Sans Mono CJK KR",monospace;font-size:9pt;break-inside:avoid}'''
page='<!doctype html><html lang="ko"><meta charset="utf-8"><title>MNIST UMAP 상세보고서</title><style>'+css+'</style><body>'+''.join(ht)+'</body></html>'
(OUT/'MNIST_UMAP_상세보고서.html').write_text(page)
HTML(string=page,base_url=str(OUT)).write_pdf(OUT/'MNIST_UMAP_상세보고서.pdf')
inputs=[D/n for n in ['generalization_repeated_results.csv','paired_tests_fixed_lambda_vs_rf.csv','generalized_center_guidance_results.csv','Center_DDPM_Generalized_100k_v2_merged_results.csv']]+[nbpath,SRC/'02_Center_Loss/2026.07.16_final report.ipynb',SRC/'06_당시실행코드_참고/run_long_center_ddpm_generalized_v2.py']
audit={'date':'2026-10-30','new_training':False,'center_rows':400,'guidance_rows':350,'unique_keys':True,'five_seeds_per_condition':True,'guidance_components_sum_100':True,'guidance_summary_matches_raw':True,'paired_t_matches_raw':True,'merged_matches_worker_union':True,'inputs':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
(OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
print('Report generated:',OUT)
