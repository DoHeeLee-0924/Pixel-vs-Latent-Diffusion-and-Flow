from pathlib import Path
import csv,re,statistics as st
import mistune
from weasyprint import HTML,CSS
from pypdf import PdfReader
P=Path(__file__).resolve().parent
S=Path('/data/ldh3122/SCLAB_2026FW/reports/20261020')
rows=list(csv.DictReader((S/'tta_all_runs.csv').open()))
bounds=list(csv.DictReader((S/'boundary_5seed_summary.csv').open()))
groups={}
for r in rows: groups.setdefault(re.sub(r'_seed\d+_online$','',r['run']),[]).append(r)
assert len(rows)==230 and len(groups)==46
names={'':'픽셀','lat1x16kl':'AE 1×16² KL','lat2x8':'AE 2×8²','lat2x8kl':'AE 2×8² KL','lat4x8kl':'AE 4×8² KL','pca2x8':'패치PCA 2×8²','umap32':'UMAP 32','gpca1024':'전역PCA 1024','lat12x8kl':'AE 12×8² KL','lat16x8kl':'AE 16×8² KL','lat1x32kl':'AE 1×32² KL','lat3x16kl':'AE 3×16² KL','lat4x16kl':'AE 4×16² KL','pca4x8':'패치PCA 4×8²'}
def label(c):
 d,m=c.split('_',1); method,_,space=m.partition('-')
 return {'mnist':'MNIST','fashion':'Fashion','cifar':'CIFAR'}[d],names[space],{'diffusion':'확산','flow':'흐름'}[method]
def avg(vals):return f'{st.mean(vals):.2f} ± {st.stdev(vals):.2f}' if len(vals)>1 else f'{vals[0]:.2f}'
def table(headers,data):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in data)
first='''# 학습시간·정확도·가장자리 효과 요약

**5개 학습 seed 통합 결과 | 2026-10-21 | 압축 보고서**

## 핵심 결론

- **MNIST:** AE와 UMAP은 확산·흐름 모두 5/5회 목표 도달. UMAP의 픽셀 대비 학습시간은 확산 약 38%, 흐름 약 23%였다.
- **Fashion-MNIST:** AE 1×16²는 두 방법 각각 4/5회 도달했지만 시간 이득은 작았다. 안정적인 속도 개선으로 보기 어렵다.
- **CIFAR-10:** 잠재공간 중 AE 4×16²만 두 방법 모두 5/5회 도달. 픽셀 대비 시간은 확산 약 75%, 흐름 약 80%였다.
- **가장자리:** 클래스 경계 방향으로 갈 때 실패가 증가하는 현상은 40조건 중 38조건에서 5개 seed 모두 재현됐다. 단순히 밀도가 낮아지는 방향에서는 31조건이었다.

## 비교 기준

| 항목 | 기준 |
|---|---|
| 실험 규모 | 시간·정확도: 46조건 × 5 seed = 230회 / 경계: 40잠재조건 × 5 seed = 200모델 |
| 목표 정확도 | 실제 테스트 이미지 분류 정확도 × 0.95 |
| 데이터별 목표 | MNIST 94.7055% / Fashion 90.3735% / CIFAR 89.3665% |
| 중단 기준 | 목표에 처음 도달한 평가 시점 또는 시간 상한 |
| 시간 상한 | 같은 데이터·seed의 픽셀 확산/흐름 중 더 긴 목표 도달 학습시간 |
| 평가 간격 | MNIST·Fashion 1,000 step / CIFAR 5,000 step; 평가당 10,000장 |
| 완료 결과 | 목표 도달 99회 / 시간 상한 내 미도달 131회 |

## 시간을 읽을 때 주의할 점

**시간은 학습시간만**이며 분류 평가·저장·표현공간 준비는 제외한다. 따라서 실제 총 실행시간의 단축률과 같지 않다. 주기적으로 평가하므로 정확한 최초 도달 시각이 아니라 **처음 확인된 도달 시각**이다.

다음 표의 도달시간은 **성공한 seed만의 평균 ± 표본 표준편차**다. 미도달을 빠른 실행으로 해석하지 않도록 도달 횟수를 함께 표시했다. 종료 정확도는 성공·미도달을 포함한 **5개 seed 전체의 종료 시점 평균 ± 표준편차**이며, 동일 시간에 측정한 정확도는 아니다.

**종합 판단:** MNIST의 시간 이득은 여러 잠재공간에서 재현됐고, CIFAR에서는 특정 AE 구조에 한정됐다. 시간 목표 달성과 별개로 클래스 경계의 생성 실패는 남아 있다.
'''
data=[]
for d in ['mnist','fashion','cifar']:
 for m in ['diffusion','flow']:
  for c,rs in groups.items():
   if rs[0]['dataset']!=d or rs[0]['method']!=m:continue
   ds,space,method=label(c); ok=[r for r in rs if r['status']=='reached']
   # Actual status vocabulary is checked below.
   ok=[r for r in rs if r['status']!='time_limit']
   data.append([ds,space,method,f'{len(ok)}/5',avg([float(r['train_seconds'])/60 for r in ok]) if ok else '—',avg([100*float(r['accuracy']) for r in rs])])
assert sum(int(x[3][0]) for x in data)==99
second='# 全条件の時間と精度\n'.replace('全条件の時間と精度','전체 조건의 시간·정확도')+'\n'+table(['데이터','공간','방법','도달','도달 학습시간(분)','종료 정확도(%)'],data)+'\n**± = seed 간 표본 표준편차.** 도달시간은 성공 seed만, 정확도는 5개 seed 전체. —는 0/5 미도달. AE 표기는 채널×공간크기²이며 KL은 KL 정규화를 뜻한다.\n'
third='''# 중심부·외곽·클래스 경계의 생성 실패

## 무엇을 가장자리로 봤는가

2차원 투영 대신 **원래 latent 좌표**에서 측정했다. 같은 클래스 실제 표본의 5-NN 평균 거리로 밀도를, 다른 클래스까지의 상대 거리로 경계를 정의했다. 클래스별 순위 하위 20%(Q1)와 상위 20%(Q5)를 비교했다.

- **밀도:** Q1 = 밀집부, Q5 = 희박한 외곽. 기하학적 중심에서의 반경을 직접 측정한 것은 아니다.
- **경계:** Q1 = 같은 클래스 내부, Q5 = 다른 클래스에 상대적으로 가까운 쪽. 점수 = d_same / (d_same + d_other).
- **실패율 = unknown + 오분류.** unknown은 실제 테스트 신뢰도의 하위 5% 임계 미만, 오분류는 임계 이상이면서 목표 클래스와 불일치다.

## 대표 조건: Q1 → Q5 실패율

'''
sel=['mnist_diffusion-umap32','mnist_flow-umap32','fashion_diffusion-lat2x8kl','fashion_flow-lat2x8kl','cifar_diffusion-lat4x16kl','cifar_flow-lat4x16kl']
bdata=[]
for c in sel:
 for metric in ['density','boundary']:
  r=next(x for x in bounds if x['condition']==c and x['metric']==metric)
  d,s,m=label(c)
  bdata.append([f'{d} {s} {m}','밀도' if metric=='density' else '경계',f"{float(r['low_failure_pct']):.1f} → {float(r['high_failure_pct']):.1f}",f"{float(r['delta_mean_pp']):+.1f} ± {float(r['delta_sd_pp']):.1f}",f"{r['positive_seeds']}/5"])
third+=table(['조건','축','실패율(%)','증가폭(pp)','증가 seed'],bdata)
third+='''
## 해석과 한계

**MNIST UMAP:** 확산의 경계 내부→경계에서 실패율은 6.7%→47.4%로 증가했다. unknown은 6.7%→37.9%, 오분류는 0.0%→9.5%였다. 사용자가 관찰한 “내부에서는 잘 생성되고 경계에서 unknown·오분류가 늘어난다”는 현상이 5개 seed에서 재현됐다.

**CIFAR AE 4×16²:** 희박한 외곽의 효과보다 클래스 경계 효과가 더 컸다. 따라서 “중심에서 멀다”와 “다른 클래스에 가깝다”는 구분해서 해석해야 한다. 전역 PCA 두 방법은 경계 증가가 각각 2/5 seed에 그쳤고, 전반적으로 실패율이 높았다.

**범위:** 경계 평가는 모델당 1,000장(총 200,000장), 실제 기준은 클래스당 100장이다. 표현공간·기준 표본·생성 난수는 고정하고 학습 seed만 바꿨다. 결과는 Q1/Q5 차이이며 모든 중간 구간에서 단조 증가하거나 경계가 실패의 원인임을 입증하지 않는다. TTA 정확도는 unknown 중 정답을 맞힌 표본도 포함하므로 여기의 정상 생성률과 다르다.

**자료:** 2026-10-20 종합 보고서의 `tta_all_runs.csv`, `boundary_5seed_summary.csv`를 재집계했다. 자세한 seed별 표·생성물은 기존 종합 보고서에 수록했다.
'''
parts=[first,second,third]
(P/'시간_정확도_가장자리_압축보고서.md').write_text('\n\n---\n\n'.join(parts))
md=mistune.create_markdown(plugins=['table'])
html='<html lang="ko"><meta charset="utf-8"><body>'+''.join(f'<section class="p{i}">{md(x)}</section>' for i,x in enumerate(parts))+'</body></html>'
css='''@page {size:A4; margin:14mm 13mm 15mm; @bottom-right{content:counter(page);font-size:9pt;color:#597482;} @bottom-left{content:"SCLAB · 5-seed 결과 요약 · 2026-10-21";font-size:8pt;color:#597482;}}body{font-family:"Noto Sans CJK KR",sans-serif;font-size:9pt;line-height:1.55;color:#243746}section{break-before:page}section:first-child{break-before:auto}h1{font-size:20pt;color:#12627a;margin:0 0 12pt}h2{font-size:12pt;color:#12627a;margin:13pt 0 6pt}p{margin:6pt 0}table{border-collapse:collapse;width:100%;font-size:8pt;line-height:1.4;margin:9pt 0}th{background:#e7f0f3;color:#13556b;border-bottom:1.4pt solid #16778a}td,th{text-align:left;padding:5pt 4pt;border-bottom:.4pt solid #d5e1e7}tr:nth-child(even){background:#f5f8fa}tr{break-inside:avoid}ul{padding-left:17pt}li{margin:5pt 0}.p1 table{font-size:7.6pt;line-height:1.18}.p1 td,.p1 th{padding:2.4pt 3pt}.p1 h1{font-size:18pt}.p2 table{font-size:7.4pt}.p2 td,.p2 th{padding:4pt 3pt}'''
(P/'시간_정확도_가장자리_압축보고서.html').write_text(html)
pdf=P/'시간_정확도_가장자리_압축보고서.pdf'
HTML(string=html).write_pdf(pdf,stylesheets=[CSS(string=css)])
r=PdfReader(pdf);print('pages',len(r.pages));print('rows',len(data),'boundary rows',len(bdata))
for i,p in enumerate(r.pages): print(i+1,p.extract_text()[:60])
