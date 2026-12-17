import json,html
from pathlib import Path
p=Path(__file__).parent
rows=json.loads((p/'class_summary.json').read_text())
real=json.loads((p/'real_reference.json').read_text())['correct']
names=['물고기','개','카세트 플레이어','전기톱','교회','프렌치 호른','쓰레기 수거차','주유기','골프공','낙하산']
notes=['물고기 몸통이 정돈된 사례와 흐릿하거나 사람이 더 두드러진 사례가 함께 있음.', '흰색·갈색 털 영역은 정돈되지만 얼굴과 다리가 생략되거나 몸통이 잘리는 사례가 있음.', '손잡이·스피커·직사각형 외곽이 비교적 읽히는 사례가 있으나 번짐도 남음.', '윤곽이 단순해져도 톱날·손잡이 구조가 불명확하거나 배경만 남는 사례가 많음.', '아치·첨탑이 읽히는 사례와 건물 일부·배경으로 흐려진 사례가 혼재.', '관악기 특유의 관·밸브가 흐려지고 무늬나 덩어리만 남는 사례가 있음.', '트럭 외곽이 정돈된 사례가 있지만 차체·바퀴 디테일 소실과 흐림도 있음.', '기둥 형태는 남아도 호스·노즐·표시창이 부족한 사례가 많음.', '구형 윤곽과 표면 패턴이 비교적 명확한 사례가 많지만 찌그러진 공도 있음.', '천과 매달린 물체의 실루엣이 비교적 정돈된 사례가 있으며 하늘만 남는 사례도 있음.']
s='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>형태와 CNN 클래스 일치 분리 평가</title><style>body{font:16px/1.7 sans-serif;max-width:1300px;margin:35px auto;padding:20px}table{border-collapse:collapse;width:100%}td,th{padding:9px;border:1px solid #ccc}img{width:100%}h1,h2{color:#193c60}</style><h1>20,000 → 50,000 step: 형태와 클래스 일치 분리 평가</h1><p>2026-12-05. 재학습 없이 저장된 샘플 재평가. EMA는 각 시점 300장, 동일 seed 31001~31003 및 클래스·샘플 위치로 비교. Raw도 동일 300장씩 재분류하여 CSV에 보관.</p><h2>핵심 결론</h2><p>육안으로 일부 샘플의 색 번짐과 불규칙한 왜곡이 줄고 외곽이 정돈되었다. 그러나 흐림·세부 소실·배경만 남는 샘플도 있다. 따라서 CNN 하락을 곧바로 전체 형태 악화로 해석할 수 없으며, 반대로 모든 형태가 좋아졌다고도 판단할 수 없다.</p><p>EMA CNN 요청 클래스 일치율은 41.7%(125/300) → 37.3%(112/300). 클래스별 변화는 다르며 개·낙하산은 상승했다. CNN은 사람의 정답 판정이 아니므로, 불일치만으로 클래스 조건 실패를 확정하지 않는다.</p><h2>클래스별 EMA 결과와 형태 관찰</h2><p>생성 수치는 클래스당 30장. 원본은 같은 학습 subset의 클래스당 100장으로 독립 검증 성능이 아니다. 형태 관찰은 3개 seed 전체 그리드를 본 정성적 평가이며, 블라인드 다중 평가자 점수나 형태 정확도 %가 아니다.</p><table><tr><th>클래스</th><th>원본 CNN</th><th>20k CNN</th><th>50k CNN</th><th>형태 관찰</th></tr>'''
for i,r in enumerate([r for r in rows if r['weights']=='ema']):
 a=r['20000']['correct'];b=r['50000']['correct']
 s+=f'<tr><td>{names[i]}</td><td>{real[i]}%</td><td>{a}/30 ({100*a/30:.1f}%)</td><td>{b}/30 ({100*b/30:.1f}%)</td><td>{notes[i]}</td></tr>'
s+='</table><h2>같은 위치의 이미지 비교</h2><p>각 열은 요청 클래스. 두 줄씩 위 20k / 아래 50k. 이미지 아래 CNN 예측을 표시했다. 녹색은 요청 클래스 일치, 빨간색은 불일치다. 색은 형태 평가가 아니다. 전체 샘플을 누락 없이 표시했으며, 확대는 브라우저 줌을 사용한다.</p>'
for seed in [31001,31002,31003]:s+=f'<h3>Seed {seed}</h3><a href="paired_ema_seed{seed}.png"><img src="paired_ema_seed{seed}.png"></a>'
s+='''<h2>다음 판단 기준</h2><p>형태와 클래스 일치를 분리해 보고, 특히 원본에서도 CNN이 약한 클래스는 생성 모델 문제로 단정하지 않는다. 다음 진단에서는 고정 체크포인트의 생성 단계 수만 바꾸거나, 사람의 클래스 판정과 CNN 판정을 대조해 조건 반영 문제와 평가기 문제를 구분할 수 있다. 본 작업에서는 추가 학습이나 생성 설정 변경을 하지 않았다.</p><p>저장된 half precision 샘플을 float32로 변환하여 CPU에서 동일 CNN·전처리로 재평가했다. 총 클래스 일치 수는 이전 GPU 평가와 일치했다. 관찰된 차이에 통계적 유의성이나 인과를 부여하지 않는다.</p><p><a href="predictions.csv">전체 1,200개 CNN 예측 CSV</a> · <a href="class_summary.json">클래스별 집계</a></p></html>'''
(p/'report.html').write_text(s)
