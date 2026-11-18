import argparse,csv,json,statistics as st
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t
B=Path(__file__).resolve().parents[1];R=B/'results/equal_budget_20261022';O=B/'reports/20261022_equal_budget';O.mkdir(exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--pdf',action='store_true');a=p.parse_args()
results=[json.loads(p.read_text()) for p in R.glob('*_rep*.json')];lookup={(r['run'],r['repeat']):r for r in results}
rows=[]
for r in results:
 if r['status']!='complete' or r['group']=='pixel':continue
 pixel=lookup.get((f"{r['dataset']}_{r['method']}_seed{r['training_seed']}_online",r['repeat']))
 if not pixel or pixel['status']!='complete':continue
 m=r['metrics'];base=pixel['metrics']['pixel']['accuracy']
 for key in ['density','boundary']:
  v=m[key];rows.append(dict(condition=r['run'].split('_seed')[0],group=r['group'],seed=r['training_seed'],repeat=r['repeat'],selection=key,n_candidates=r['n_candidates'],accuracy_pct=v['accuracy']*100,all_accuracy_pct=m['all']['accuracy']*100,random_accuracy_pct=m['random']['accuracy']*100,pixel_accuracy_pct=base*100,vs_all_pp=(v['accuracy']-m['all']['accuracy'])*100,vs_random_pp=(v['accuracy']-m['random']['accuracy'])*100,vs_pixel_pp=(v['accuracy']-base)*100,unknown_pct=v['unknown']*100,wrong_pct=v['wrong']*100,normal_pct=v['normal']*100,duplicate_pct=v['exact_duplicate_fraction']*100,reference_coverage_pct=v['real_reference_coverage']*100,budget_seconds=r['total_budget_seconds'],used_seconds=r['training_seconds']+r['generation_and_selection_seconds'],slack_seconds=r['slack_seconds']))
def save(name,data):
 if not data:return
 tmp=O/(name+'.tmp')
 with tmp.open('w') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 tmp.replace(O/name)
save('repeat_results.csv',rows)
seedrows=[]
groups=defaultdict(list)
for r in rows:groups[(r['condition'],r['group'],r['seed'],r['selection'])].append(r)
for (condition,group,seed,selection),rs in groups.items():
 if len(rs)!=3:continue
 record=dict(condition=condition,group=group,seed=seed,selection=selection,repeats=3)
 for key in ['n_candidates','accuracy_pct','all_accuracy_pct','random_accuracy_pct','pixel_accuracy_pct','vs_all_pp','vs_random_pp','vs_pixel_pp','unknown_pct','wrong_pct','normal_pct','duplicate_pct','reference_coverage_pct']:
  record[key]=st.mean(r[key] for r in rs)
 seedrows.append(record)
save('seed_results.csv',seedrows)
summary=[];groups=defaultdict(list)
for r in seedrows:groups[(r['condition'],r['group'],r['selection'])].append(r)
for (condition,group,selection),rs in groups.items():
 out=dict(condition=condition,group=group,selection=selection,n_seeds=len(rs))
 for key in ['accuracy_pct','vs_all_pp','vs_random_pp','vs_pixel_pp']:
  vals=[r[key] for r in rs];mean=st.mean(vals);sd=st.stdev(vals) if len(vals)>1 else float('nan');half=float(t.ppf(.975,len(vals)-1))*sd/len(vals)**.5 if len(vals)>1 else float('nan')
  out.update({key+'_mean':mean,key+'_sd':sd,key+'_ci_low':mean-half,key+'_ci_high':mean+half,key+'_positive_seeds':sum(v>0 for v in vals)})
 summary.append(out)
save('condition_summary.csv',summary)
finished=(R/'COMPLETE.json').exists();ncomplete=sum(r['status']=='complete' for r in results)
md=f'# 동일 시간 예산 · 생성 후 선택 실험\n\n상태: {"실행 종료" if finished else "진행 중 — 아래는 중간 결과"}. 예정 300개 실행 중 기록 {len(results)}개, 정상 완료 {ncomplete}개. 주 분석 180개 latent + 픽셀 90개 + 보조 분석 30개(학습 목표 미도달 포함).\n\n'
md+='기존 TTA의 실측 학습시간과 새로운 생성·선택 실측시간을 합산한 비교다. 학습을 다시 수행한 연속 실행 실험은 아니다. 같은 데이터·방법·학습 seed·생성 반복의 픽셀 학습+500장 생성시간을 예산으로 사용한다. 고밀도와 클래스 내부 선택은 같은 후보군에서 목표 클래스별 50장을 선택한다. 정확도는 unknown을 포함한 목표 라벨 일치율이며 정상·unknown·오분류도 CSV로 제공한다.\n\n'
md+='생성 반복 3회를 먼저 각 학습 seed 안에서 평균한 뒤 학습 seed 간 차이를 계산한다. 3회가 모두 유효하게 완료된 seed만 아래 중간 집계에 들어간다. 누락·실패를 성공으로 대체하지 않으며 보조 분석은 실패 현황과 함께 해석해야 한다. 95% 구간은 학습 seed 간 paired difference의 t 구간이고 다중비교 보정 전의 탐색적 결과다.\n\n'
md+='| 조건 | 구분 | 선택 | 완료 seed | 정확도 % | 전체 대비 pp | 무작위 대비 pp | 픽셀 대비 pp |\n|---|---|---|---|---|---|---|---|\n'
for r in summary:
 md+='| '+ ' | '.join([r['condition'],r['group'],r['selection'],str(r['n_seeds'])+'/5']+[f"{r[k+'_mean']:.2f} ± {r[k+'_sd']:.2f}" for k in ['accuracy_pct','vs_all_pp','vs_random_pp','vs_pixel_pp']])+' |\n'
md+='\n±는 학습 seed 간 표본 표준편차다. 반복별·seed별 수치와 신뢰구간은 CSV에 저장한다. 정확도 향상과 함께 중복률·실제 참조 표본 커버리지를 확인한다. 참조 커버리지는 고정 1,000개 실제 학습 latent 중 선택 결과의 같은 클래스 최근접 참조로 사용된 비율이며 다양성의 보조 지표다.\n\n'
failed=[r for r in results if r['status']!='complete']
md+='## 미도달·예산 실패\n\n'+ ('현재 기록 없음.\n' if not failed else '\n'.join(f"- {r['run']} / 반복 {r['repeat']}: {r['status']}" for r in failed))
tmp=O/'동일시간예산_실험결과.tmp';tmp.write_text(md);tmp.replace(O/'동일시간예산_실험결과.md')
if a.pdf:
 import mistune
 from weasyprint import HTML,CSS
 HTML(string='<meta charset="utf-8">'+mistune.create_markdown(plugins=['table'])(md)).write_pdf(O/'동일시간예산_실험결과.pdf',stylesheets=[CSS(string='@page{size:A4 landscape;margin:15mm}body{font-family:"Noto Sans CJK KR";font-size:9pt;color:#243746}h1,h2{color:#12627a}table{width:100%;border-collapse:collapse;font-size:8pt}td,th{padding:5pt;border-bottom:1px solid #ccd9df}th{background:#e7f0f3}')])
print('SUMMARY',len(results),'/300;',ncomplete,'complete',flush=True)
