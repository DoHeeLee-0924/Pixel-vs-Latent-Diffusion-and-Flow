#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""report_*.ipynb 를 만든다 (실행은 하지 않는다).

노트북 5종이 **같은 틀**을 쓰도록 여기서 한 번에 찍어낸다. 손으로 5개를 따로
고치면 표와 그림이 서로 어긋난다. 내용을 바꾸려면 이 파일을 고치고 다시 돌린 뒤
`jupyter nbconvert --execute` 로 출력을 채운다.

    python build_reports.py && ./run_reports.sh
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

ANCHOR = '''# ── 경로 앵커 ──────────────────────────────────────────────────────
# 이 노트북은 Latent_Generalization/ 안에서 돈다. 그림 경로(figures/...)가
# 상대경로라 작업 디렉토리를 여기로 고정한다.
import os, sys
from pathlib import Path
HERE = Path(os.environ.get("LG_ROOT", "/home/ldh3122/SCLAB_2026FW/Latent_Generalization")).resolve()
os.chdir(HERE); sys.path.insert(0, str(HERE))

import common as L
import pandas as pd
d = L.load()
print("불러온 줄:", len(d), "· run:", d.run.nunique(), "· 데이터셋:", list(d.dataset.cat.categories))
'''

SAMPLER_MD = """## 8. 샘플러 — 통제 안 됐던 변수

`DEFAULT_SAMPLER = {"diffusion": "ddim", "flow": "euler"}` 는 **근거를 적어둔 규약이
아니라 코드 기본값**이었다. NFE·guidance 는 왜 그 값인지 적었는데 샘플러만 빠져 있었다.

두 방법을 **같은 노이즈 예산**의 확률적 샘플러로 맞춰 28 run 을 다시 쟀다
(n=10,000 · seed 0 · NFE 100 · w=1, 학습은 그대로. 생성·채점만 다시).

> ⚠ 이 표의 `이득` 을 "확률적 샘플러가 더 좋다" 의 근거로 쓸 때 주의. 이 지표는
> churn 에 **단조**라 세기를 올리면 계속 오른다. 규약을 세기 계산으로 고정한 이유가
> 그것이고, 고른 값(churn 0.760)은 **시험한 값 중 최고가 아니다**.
"""

SAMPLER_READ_MD = """### 읽는 법

- **28 run 전부 개선했고 unknown 도 대체로 같이 내려갔다.** 정확도와 확신도가 같은
  방향으로 움직이는 것은 "실제로 더 나은 그림" 이라는 신호다 (예외: CIFAR 패치PCA 는
  unknown 이 올랐다 — 정확도만 오르고 확신은 준 자리라 따로 봐야 한다).
- **결론은 안 바뀐다.** 순위와 격차가 유지되고, 바뀐 것은 **절대값이 보수적으로
  잡혀 있었다**는 점이다.
- **RQ2 는 오히려 강해졌다.** 결정론 비교에서 유일한 예외였던 CIFAR AE 16x8x8 의
  1.18%p 가 세기를 맞추면 0.56%p 로 줄어 사라진다. 그 격차는 방법 차이가 아니라
  **확률성을 확산 쪽만 켜고 있었던 차이**였다.
- **회복률**(= 이득 ÷ 천장까지 남은 여유)로 보면 압축을 **안 한** 픽셀이 AE 잠재보다
  높다. 확률적 샘플러는 잠재공간 전용 장치가 아니다.
- MNIST 패치PCA 는 확산·흐름 **양쪽 다** 천장을 넘는다 (76.83% 대비 78.96·78.67%).
  한 방법의 인공물이 아니라 전형성 효과(§2-2)로 읽어야 한다.
"""

RULES_MD = """## 평가 규약

| | |
|---|---|
| **Diffusion (DDPM)** | DDPM 계열 확산 — cosine 스케줄 · **v-예측** · zero-terminal-SNR, 생성은 **DDPM ancestral (eta=1)**. 워크숍의 "DDPM" 은 DDIM 샘플링·ε-예측이었다 |
| **Rectified Flow (SDE)** | Flow Matching 을 σ_min=0 · 독립 짝짓기 · 균일 t 로 쓴 것 = 직선 경로 RF. 생성은 **euler_sde (churn=0.760)** |
| **샘플러 (2026-09-23 확정)** | 두 방법 다 **확률적**으로 맞춘다. 한쪽만 켜면 "방법의 차이" 가 아니라 "샘플러를 한쪽만 바꾼 차이" 가 RQ2 에 섞인다. 세기는 **계산으로** 맞춘다 — 확산 eta=1 의 대표 스텝(중앙값) 주입량과 같아지는 churn 이 0.760 (`match_check.py`). **성능으로 고른 값이 아니다**: 이 지표는 churn 에 단조라 더 큰 값이 늘 이긴다 |
| **공통** | 두 방법이 UNet 백본·학습루프·평가를 그대로 공유한다. 다른 것은 목적함수와 샘플러뿐 |
| **분류기** | ResNet9 (`gm/classifier.py`). 세 데이터셋 같은 구조·같은 학습 |
| **정확도** | 생성 이미지가 **목표 클래스**로 분류된 비율. unknown 도 분모에 포함 |
| **unknown** | max-softmax < 임계값. 임계값은 **실제 테스트셋 분포의 하위 5%** 지점 |
| **guidance** | **없음 (w=1.0)**. CFG 는 정확도를 사고 다양성을 파는 손잡이라 끈다 |
| **NFE** | 100 고정. 샘플러 예산 차이를 비교에서 뺀다 |

세 줄을 항상 같이 본다 — `real`(실제 데이터, 분류기 상한) · `recon`(그 공간의 복원
천장) · `gen`(생성물). **생성물이 `recon` 을 넘으면 품질이 아니라 전형성을 재고 있다는
신호다.**

> 학습량이 데이터셋마다 다르다: MNIST·Fashion 30k step, CIFAR 100k step.
> 같은 데이터셋 안에서 표현공간끼리 비교하는 것이 이 표의 목적이다.
"""


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(True)}


def notebook(cells):
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"}},
        "nbformat": 4, "nbformat_minor": 5}


def space_report(key, spaces, title, intro):
    """표현공간 하나짜리 리포트. 비교를 위해 pixel 을 항상 같이 놓는다."""
    sp = repr(spaces + ["pixel"]) if "pixel" not in spaces else repr(spaces)
    cells = [
        md(f"# {title}\n\n{intro}\n"),
        code(ANCHOR),
        md(RULES_MD),
        md("## 1. 요약 — 전체 정확도와 unknown\n\n"
           "`천장대비%p` 가 양수면 생성물이 그 공간의 복원 천장을 넘었다는 뜻이다."),
        code(f'SPACES = {sp}\n'
             'L.fmt(L.summary_table(d, SPACES))'),
        md("## 2. 그림 — 생성 · 천장 · 실제를 한 줄에\n\n"
           "점 = 생성 정확도, 초록 세로선 = 그 공간의 복원 천장, 점선 = 실제 데이터. "
           "점과 초록선 사이 회색 막대가 **생성에서 잃은 몫**이다."),
        code('L.plot_overall(d, SPACES)'),
        md("## 3. 떨어진 정확도는 어디서 잃었나\n\n"
           "실제 − 생성 = **(실제 − 천장) 표현공간이 잃은 몫** + **(천장 − 생성) 생성모델이 잃은 몫**. "
           "픽셀은 표현공간 몫이 0 이다."),
        code('L.plot_loss_decomposition(d, SPACES)'),
        md("## 4. 클래스별 정확도\n\n워크숍 발표의 그 그림. 어느 클래스에서 무너지는지가 본론이다. "
           "막대는 **같은 step 예산만** 그리고, 모든 run 은 아래 히트맵에 있다."),
        code('for ds in L.DS_ORDER:\n'
             '    L.plot_per_class(d, ds, SPACES)\n'
             '    L.plot_per_class_heatmap(d, ds, SPACES)'),
        md("## 5. 클래스별 unknown"),
        code('for ds in L.DS_ORDER:\n'
             '    L.plot_per_class_heatmap(d, ds, SPACES, metric="unknown")'),
        md("## 6. 판정\n\n아래 문장은 **표에서 직접 계산**한 것이다. 손으로 쓴 결론과 표가 어긋나지 않게 한다."),
        code(f'L.verdict(d, {sp}, "{title}")'),
        md("## 7. 샘플\n\n클래스별로 한 줄(0~9). 숫자가 좋아도 그림이 무너져 있으면 "
           "분류기만 속인 것이다."),
        code('runs = sorted(L.overall(d).query("kind==\'gen\' and space_kind in @SPACES").run.unique())\n'
             'for r in runs[:4]:\n'
             '    print(r); L.show_grids(f"{r}_*.png", n=1, width=380)'),
    ]
    return notebook(cells)


def final_report():
    cells = [
        md("# report_final — 기준선과 모든 표현공간을 한 표에\n\n"
           "질문: **표현공간을 바꾸면 생성 품질이 유지되는가. 그리고 그 답이 "
           "데이터셋을 바꿔도 같은가.**\n\n"
           "되면 되는 대로, 안 되면 안 되는 대로 적는다. 손잡이(λ·CFG·샘플러)를 돌려 "
           "되는 조건을 찾지 않는다.\n"),
        code(ANCHOR),
        md(RULES_MD),
        md("## 1. 전체 표\n\n한 줄 = 한 (데이터셋, 표현공간, 방법)."),
        code('t = L.summary_table(d)\nL.fmt(t)'),
        md("## 2. 데이터셋 × 표현공간 — 정확도"),
        code('L.plot_overall(d, title="표현공간별 생성 정확도")'),
        md("## 3. 픽셀 기준선 대비\n\n"
           "각 표현공간이 **같은 데이터셋 · 같은 방법의 픽셀 baseline** 에서 몇 %p 떨어지는가.\n\n"
           "**예산을 섞지 않는다.** `같은 step` 은 픽셀과 학습 step 수가 같고, `같은 시간` 은 "
           "픽셀의 학습 벽시계 시간(CIFAR 4.7h)만큼 학습한 것이다. 같은 시간 run 은 CIFAR 에만 있다."),
        code('delta = (t.pivot_table(index=["dataset","space","budget"], columns="method",\n'
             '                       values="픽셀대비", aggfunc="first", observed=True) * 100)\n'
             'delta = delta.rename(columns=L.METHOD_LABEL).round(2)\n'
             'delta = delta[delta.index.get_level_values("space") != "pixel"]\n'
             'delta'),
        md("### 이 표를 데이터셋끼리 비교할 때 주의\n\n"
           "**압축비가 데이터셋마다 다르다.** 남아 있는 AE 체크포인트가 MNIST·Fashion 은 "
           "8배 압축(2x8x8), CIFAR 은 3배 압축(4x16x16 · 16x8x8)뿐이다. CIFAR 12배 압축 AE "
           "(4x8x8)는 체크포인트가 지워져 있었다. 그래서 '같은 압축에서 데이터셋만 바꾼' "
           "비교가 아니다 — CIFAR 은 **압축을 훨씬 약하게 걸고도** 이 정도 떨어진다고 읽어야 한다.\n\n"
           "PCA 는 재학습 중이며 MNIST·Fashion 8배, CIFAR 12배로 원래 설정 그대로 돌린다."),
        md("## 4. 떨어진 정확도는 어디서 잃었나\n\n"
           "실제 − 생성 = **(실제 − 천장) 표현공간이 잃은 몫** + **(천장 − 생성) 생성모델이 잃은 몫**.\n\n"
           "초록이 길면 표현공간이 정보를 이미 버린 것이고, 빨강이 길면 정보는 남아 있는데 "
           "생성모델이 그 공간을 못 배운 것이다. 빨강이 **음수**(천장 초과)면 지표가 깨진 신호다."),
        code('L.plot_loss_decomposition(d)'),
        md("## 5. 클래스별 — 어디서 무너지는가"),
        code('for ds in L.DS_ORDER:\n'
             '    L.plot_per_class_heatmap(d, ds)'),
        md("## 6. 비용\n\n정확도만으로는 표현공간을 고를 수 없다. 학습·생성·1회성 준비 시간을 같이 놓는다.\n\n"
           "> ⚠ 이 서버는 공유 장비다. `생성s/1k` 와 `학습h` 는 GPU 경합에 오염된다. "
           "배수는 참고값으로만 읽을 것."),
        code('c = t[["dataset","space","method","budget","compression","step","train_h","sec_per_1000","acc"]].copy()\n'
             'c["acc"] = (c.acc*100).round(2); c["method"] = c.method.map(L.mlabel)\n'
             'display(c.sort_values(["dataset","space","budget","method"]).reset_index(drop=True))'),
        md(LINK_INTRO_MD),
        code(CELL_SCREEN),
        md("**천장으로는 구분이 안 되는데 실제로는 갈린 쌍** — σ 가 값을 하는 자리다."),
        code(CELL_GAP),
        md(LINK_READ_MD),
        md(LINK_CAVEAT_MD),
        md(SAMPLER_MD),
        code('sc = L.sampler_compare()\n'
             'v = sc[["dataset","space","method","budget","결정론","확률","이득","천장","회복률"]]\n'
             'display(v.round(2))\n'
             'print(f"{len(sc)} run 중 개선 {int((sc.이득>0).sum())}개 · "\n'
             '      f"평균 {sc.이득.mean():+.2f}%p · 최소 {sc.이득.min():+.2f} · 최대 {sc.이득.max():+.2f}")'),
        md("### 8-2. RQ2 — 세기를 맞추면 두 방법이 더 붙는다\n\n"
           "같은 (데이터셋·공간·예산)에서 `Diffusion − Flow`. 결정론일 때와 규약일 때를 나란히 둔다."),
        code('gp = L.rq2_gap()\n'
             'display(gp.round(2))\n'
             'for c in ["결정론","확률(규약)"]:\n'
             '    print(f"{c:>9}: 평균 |차이| {gp[c].abs().mean():.2f}%p · '
             '최대 {gp[c].abs().max():.2f}%p · 0.5%p 이내 {int((gp[c].abs()<=0.5).sum())}/{len(gp)}")'),
        md(SAMPLER_READ_MD),
        md("## 9. 판정"),
        code('L.verdict(d, ["pixel"], "픽셀 (기준선)")\n'
             'L.verdict(d, ["pca"], "패치 PCA")\n'
             'L.verdict(d, ["gpca"], "전역 PCA")\n'
             'L.verdict(d, ["latent"], "AE")\n'
             'L.verdict(d, ["umap"], "UMAP")'),
    ]
    return notebook(cells)


CEIL_INTRO_MD = """## 복원 천장이란

**실제 테스트 이미지를 그 공간에 넣었다 빼기만 한 것**을 CNN 으로 채점한 값이다.
생성은 개입하지 않는다. 생성물도 결국 같은 디코더를 통과하므로 이 값이 상한이 된다.

> ★ **반드시 테스트셋으로 잰다.** 분류기는 학습셋 전체로 학습됐으므로 학습셋으로 재면
> 외운 이미지를 채점하는 값이 되어 CIFAR 기준 **+6.9%p** 부풀려진다. 학습셋 기준
> CIFAR 3배 천장이 99.47% 로 **실제 정확도 94.07% 보다 높게** 나온 것이 그 증거였다
> (`gm/latent.py:recon_ceiling`, 2026-09-21 수정).

> ⚠ `../Generate_Model/results/eval_*.csv` 의 복원천장 행과 `ceiling_cifar.csv` 는 아직
> 옛 방식(학습셋) 값이다. 이 노트북 값과 **섞어 인용하면 안 된다.**"""

CEIL_READ_MD = """### 읽는 법

- **같은 차원이라도 구조가 결정적이다.** MNIST 8배·128차원에서 패치 PCA 76.8% vs
  전역 PCA 99.6%. 조각내면 조각 간 상관을 못 쓰고, 획이 조각보다 얇으면 사라진다.
- **패치 PCA 가 늘 나쁜 건 아니다.** CIFAR 1.5배에서는 AE 를 앞선다. 쥐어짤 때만
  비선형이 필요하다.
- **설명분산·PSNR 은 예측력이 없다.** CIFAR 12배 패치 PCA 는 분산을 91.8% 설명하는데
  천장이 35.5% 다. 버려진 것이 하필 클래스를 가르는 경계·질감이면 지표상 작아도 치명적이다."""

SIGMA_WHY_MD = """### ★ 이름을 바로잡는다 — 이건 '천장' 이 아니다

처음에 이 값을 **노이즈 내성**이라 불렀는데 틀린 이름이다. 천장(상한)이라면 실제 생성 결과가
그 아래에 있어야 하는데, **σ=0.3 은 9개 공간 전부에서 실제보다 낮다.**

| 기준 | 실제 생성보다 **위**에 있는 경우 | 평균 차이 |
|---|---|---|
| **σ=0** | **8 / 9** | **+3.70%p** ← 진짜 상한 |
| σ=0.1 | 6 / 9 | +1.27%p |
| σ=0.2 | 3 / 9 | −4.13%p |
| **σ=0.3** | **0 / 9** | **−11.12%p** |

그래서 아래처럼 부른다.

- **σ=0 = 복원 천장.** 상한이 맞다. 생성은 이 위로 못 올라간다(예외 1건은 §2-2 의
  전형성 효과)
- **σ>0 = 노이즈 내성.** 상한이 아니라 **스트레스 테스트**다. 수준(몇 %)이 아니라
  **순위**를 읽는 값이다

### 그래도 쓰는 이유

CIFAR 3배의 두 AE 는 천장(σ=0)이 92.80% vs 92.51% 로 **0.29%p 밖에 안 다른데**
실제 생성은 88.1% vs 75.2% 로 **12.93%p** 갈렸다. σ=0.3 은 그 격차를 13.60%p 로 잡아낸다.
**천장은 둘을 구분하지 못하고, 노이즈 내성은 구분한다.**

### 한계 (같이 읽을 것)

- 넣는 오차는 **방향 없는 등방 잡음**이다. 확산이 실제로 내는 오차는 차원끼리 얽혀 있고
  치우쳐 있다. **비슷한 상황을 흉내 낸 것이지 같은 것이 아니다.**
- 실제와 맞아떨어지는 σ 는 공간마다 0~0.25 로 다르다 → **절대값 예측 불가**
- 지금 검증은 답을 아는 run 으로 한 **사후적합**이다 (§7 참조)"""

SIGMA_VERDICT_MD = """**판정: 후보를 거르는 용도로는 쓸 수 있다. 절대값 예측에는 못 쓴다.**

- 전체 순위상관이 σ=0 의 **0.806 → σ=0.25 의 0.979** 로 오른다 (순위 한정)
- 다만 CIFAR 안에서는 σ=0 도 이미 순위를 맞혔다(0.934 고정). σ 가 고친 것은 **격차의
  크기**이고, 순위까지 고친 것은 Fashion(0.478 → 0.956)이다
- **실효 σ 는 0~0.25 로 공간마다 다르다.** 그런데 그 분포 자체가 해석된다 — 패치 PCA 는
  0~0.05(생성이 천장에 붙음 = 모델은 병목이 아님), AE 는 0.1~0.25. 그리고 **같은 공간을
  더 오래 학습하면 실효 σ 가 내려간다**(0.25 → 0.2 → 0.15). "실효 σ = 확산이 남긴 잠재
  오차" 라는 해석이 자기모순 없이 맞아떨어진다"""

DIAG_MD = """**모델 탓이 아니다.** 16x8x8 쪽 확산모델이 모든 t 에서 잠재를 **더 정확히**
맞히는데(t=500 에서 RMSE 0.356 vs 0.409), 디코딩하면 더 나쁘다(73.4% vs 87.5%).

원인은 디코더의 오차 증폭이다. 잠재 한 칸이 책임지는 픽셀이 16x8x8 은 **16개**,
4x16x16 은 **4개** — 한 칸이 틀리면 번지는 범위가 4배다.

> **실무 규칙**: 같은 압축비·같은 차원이면 **채널을 늘리지 말고 공간 해상도를 남겨라.**
> LDM 계열이 f=4~8 에 채널 3~4 를 쓰는 관행과 같은 방향이다."""

EPOCH_MD = """**천장이 낮을 때만 투자 가치가 있다.** CIFAR 12배에서 30→120 epoch 은
+5.1%p, width 128→192 는 +2.8%p 다. 반면 6배에서는 +1.4%p, Fashion 8배는 +0.4%p 로
미미하다."""

CELL_COMP_PLOT = "cl = L.load_ceilings()\nL.plot_compression_curve(cl)"

CELL_COMP_TABLE = """t = cl[(cl.epochs.isin([0, 30])) & (cl.width.isin([0, 128]))]
cols = ["space", "compression", "ceiling", "unknown", "psnr", "explained_var"] + L.SIGMA_COLS
for ds in L.DS_ORDER:
    print(f"=== {L.DSN[ds]}")
    display(t[t.dataset == ds].sort_values("compression")[cols].reset_index(drop=True))"""

CELL_SV_PLOT = "sv = L.load_sigma_validation()\nL.plot_sigma_validation(sv)"

CELL_SV_TABLE = """from scipy.stats import spearmanr
cols = [c for c in sv.columns if c.startswith("s") and c[1:].replace(".", "").isdigit()]
rows = []
for ds, g in sv.groupby("dataset", observed=True):
    if len(g) < 3:
        continue
    rows.append(dict(데이터셋=L.DSN[ds], n=len(g),
                     **{c: round(spearmanr(g[c], g.gen).statistic, 3) for c in cols}))
rows.append(dict(데이터셋="전체", n=len(sv),
                 **{c: round(spearmanr(sv[c], sv.gen).statistic, 3) for c in cols}))
display(pd.DataFrame(rows))
print("실효 σ (생성 정확도와 가장 가까운 σ):")
display(sv.groupby(["dataset", "space"], observed=True)[["gen", "eff_sigma"]].first())"""

CELL_DIAG = """dd = L.load_decoder_diag()
display(dd.pivot_table(index=["space", "cell_px", "amplification"], columns="t",
                       values=["x0_rmse", "decoded_acc"], observed=True).round(3))"""

CELL_EPOCH = """ep = cl[cl.kind == "ae"]
display(ep[["dataset", "space", "compression", "width", "epochs", "ceiling"] + L.SIGMA_COLS]
        .sort_values(["dataset", "compression", "width", "epochs"]).reset_index(drop=True))"""


UMAP_CEIL_MD = """## 복원 천장 — 2026-09-21 측정 완료

생성은 아직이지만 **천장은 쟀다.** 천장이 답을 정해버리는 경우가 있어서 확산보다 먼저 본다.
디코더는 `umapspace.py` 가 실제 쌍 (UMAP(x), x) 으로 학습한 것이다 — 천장 측정에는 이게
맞다(평가점이 전부 데이터가 있는 영역이다). 생성용으로는 `inverse_transform` 쌍이 필요하다."""

UMAP_READ_MD = """### 읽은 것

**① CIFAR 은 천장에서 죽는다.** k=2·8·32 전부 15.7~15.9% 로 무작위(10%)보다 6%p 높고
unknown 이 60% 다. **차원을 16배 올려도 달라지지 않는다.** 과거 측정(12.5%)과 같은 결론이고,
이번에는 k 를 올려도 안 된다는 것까지 확인됐다.
→ **CIFAR UMAP 은 생성을 돌리지 않는다.** 천장이 이미 답이고, 확인하려고 12시간을 태우지 않는다.

**② MNIST 는 k 에 완전히 무감각하다** (k=2 → 32 에서 93.96 → 94.00%). 그런데 PSNR 은 16dB 다.
**복원이 된 게 아니라 클래스 정체만 남은 것이다** — 디코더가 그 영역의 전형적인 숫자를 그리고
CNN 이 "3 처럼 생겼다" 고 채점한다. UMAP 은 클래스 군집을 보존하도록 설계된 방법이라 이 지표에
구조적으로 유리하다.

**③ unknown 이 그 사정을 짚는다.** MNIST UMAP k=2 의 unknown 은 24.1% (AE 는 5.1%).
정확도 한 칸만 보면 "512배 압축에 94%" 로 읽히는 것을 unknown 이 정정한다."""

CELL_UMAP_TABLE = """cl = L.load_ceilings()
u = cl[cl.kind == "umap"]
cols = ["dataset", "space", "compression", "ceiling", "unknown", "psnr"] + L.SIGMA_COLS
display(u[cols].sort_values(["dataset", "compression"]).reset_index(drop=True))"""


LINK_INTRO_MD = """## 7. 돌리기 전에 고를 수 있었나 — 예측과 실제

`report_ceilings.ipynb` 는 **확산을 돌리기 전에** 잴 수 있는 것들을 모아둔 자리다.
그 값으로 후보를 걸렀다면 실제로 맞았을까? 이 절이 두 노트북을 잇는다.

선별 기준 후보는 둘이다.

| 기준 | 무엇 |
|---|---|
| **σ=0 — 복원 천장** | 실제 이미지를 왕복시킨 정확도. **진짜 상한**이다(실측 8/9에서 실제 생성보다 위) |
| **σ>0 — 노이즈 내성** | 잠재에 오차를 섞고 잰 값. **상한이 아니다** — σ=0.3 은 9/9 에서 실제보다 낮다. 수준이 아니라 **순위**를 읽는 값 |

둘 다 **1분**이면 나온다. 학습은 조건당 1~2시간이다."""

LINK_CAVEAT_MD = """> ### ⚠ 이건 사후적합이다
>
> 노이즈 내성을 검증한 run 이 곧 여기서 '예측' 하는 대상이다. 답을 보고 나서 맞혔다고
> 말하는 셈이라, **진짜 예측력의 증거가 아니다.**
>
> 진짜 검증은 **아직 안 돌린 공간**에 대해 예측을 먼저 적어두고 나중에 맞춰보는 것이다.
> 다음 실험(전역 PCA 생성)이 그 자리다 — 노이즈 내성에서 전역 PCA 는 AE 를 10~25%p 앞서는데,
> 이 저장소의 과거 기록은 "평평한 잠재 + MLP 는 CIFAR 에서 실패"(PCA-1024 천장 88% →
> 확산 19.5%)라고 적고 있다. **둘 중 하나는 틀렸다.** 그 판정이 노이즈 내성의 첫 진짜 시험이다."""

LINK_READ_MD = """### 읽은 것

표는 **적중/오답이 아니라 손해(regret)** 로 읽는다. 후보가 0.08%p 차이로 갈릴 때
"틀렸다" 는 말은 의미가 없고, **그 기준으로 골랐을 때 실제로 몇 %p 를 잃는가** 가
답해야 할 질문이기 때문이다.

| 기준 | 평균 손해 | 최악 |
|---|---|---|
| σ=0 (복원 천장) | 0.10%p | 0.30%p |
| σ=0.2 · σ=0.3 | **0.00%p** | **0.00%p** |

- **σ 쪽이 이긴다. 다만 차이가 0.1%p 수준이라 실질적 이득은 작다.** 지금 후보군
  (데이터셋당 공간 3종)에서는 **천장만으로도 충분했다** — 최악 후보인 패치 PCA 가
  천장에서 이미 20~40%p 뒤처져 쉽게 걸러지기 때문이다.
- **σ 열이 값을 하는 곳은 "비슷해 보이는 후보들 사이"** 다. CIFAR 3배의 두 AE 는
  천장 차이가 0.29%p 라 사실상 구분이 안 되는데 실제로는 12.93%p 갈렸다. σ=0.3 은
  그 격차를 13.60%p 로 잡아낸다 (아래 표 1~4행).
- 따라서 실무 규칙 — **천장으로 거르고, 남은 후보는 σ 로 줄 세운다.**

> 주의: 노이즈 내성은 **공간의 성질**이라 Diffusion 과 Rectified Flow 를 원리상 구분하지
> 못한다. 그래서 이 표는 `공간×방법` 이 아니라 **공간 단위**로 접어서 본다.
> (처음에 방법까지 포함해 1위 적중을 세었다가, CIFAR 의 '오답' 이 공간은 맞히고 방법만
> 틀린 0.40%p 차이인 것을 보고 고쳤다)"""

CELL_SCREEN = """sv = L.load_sigma_validation()
L.screening_check(sv)"""

CELL_GAP = """# 천장으로는 구분되지 않는데 실제로는 갈린 쌍 찾기
g = sv[sv.budget == L.BUDGET_STEP] if "budget" in sv else sv
rows = []
for ds, d_ in g.groupby("dataset", observed=True):
    d_ = d_.reset_index(drop=True)
    for i in range(len(d_)):
        for j in range(i + 1, len(d_)):
            a, b = d_.loc[i], d_.loc[j]
            rows.append(dict(데이터셋=L.DSN[ds],
                             A=f"{a.space}·{L.mlabel(a.method)}",
                             B=f"{b.space}·{L.mlabel(b.method)}",
                             천장차=round(abs(a["s0"] - b["s0"]), 2),
                             σ03차=round(abs(a["s0.3"] - b["s0.3"]), 2),
                             실제차=round(abs(a.gen - b.gen), 2)))
p = pd.DataFrame(rows)
p["천장이 놓친 격차"] = (p["실제차"] - p["천장차"]).round(2)
display(p.sort_values("천장이 놓친 격차", ascending=False).head(8).reset_index(drop=True))"""


def ceilings_report():
    """생성 전에 잴 수 있는 것들 — 천장 · σ 내성 · 디코더 진단."""
    cells = [
        md("# report_ceilings — 표현공간 자체를 잰다 (생성 전)\n\n"
           "`cnn_*.csv` 가 **생성까지 간 결과**라면, 이 노트북은 **확산을 돌리기 전에** "
           "잴 수 있는 것들이다. 후보를 거르는 데 쓴다 — 한 조건에 학습 1~2시간이 드는데 "
           "여기 값은 1분이면 나온다.\n"),
        code(ANCHOR),
        md(CEIL_INTRO_MD),
        md("## 1. 압축비 ↔ 천장"),
        code(CELL_COMP_PLOT),
        code(CELL_COMP_TABLE),
        md(CEIL_READ_MD),
        md("## 2. 노이즈 내성 — 생성모델은 정확한 잠재를 주지 않는다\n\n"
           "복원 천장은 **완벽한 잠재**를 넣은 값이다. 실제 생성기는 조금씩 틀린 잠재를 "
           "내놓는다. 그래서 잠재에 노이즈 σ 를 섞고 다시 잰다 (잠재는 전부 std=1 로 "
           "정규화돼 있어 공간끼리 같은 단위다)."),
        code("L.plot_sigma_ceiling(cl)"),
        md(SIGMA_WHY_MD),
        md("## 3. 노이즈 내성은 믿을 만한가 (n=22 검증)\n\n"
           "사례 하나로 도구를 정당화하면 안 되므로, 생성 결과가 이미 있는 **모든** 잠재 "
           "run 에 대해 σ 천장을 재고 순위 상관을 봤다."),
        code(CELL_SV_PLOT),
        code(CELL_SV_TABLE),
        md(SIGMA_VERDICT_MD),
        md("## 4. 확산이 못 배운 건가, 디코더가 약한 건가\n\n"
           "**1-step x0 오차**는 디코더를 통과시키지 않으므로 순수 모델 실력이고, "
           "**증폭률**은 디코더 쪽 성질이다."),
        code(CELL_DIAG),
        md(DIAG_MD),
        md("## 5. AE 학습량·용량은 언제 값어치가 있나"),
        code(CELL_EPOCH),
        md(EPOCH_MD),
    ]
    return notebook(cells)


def umap_report():
    cells = [
        md("# report_umap — UMAP 2D\n\n**미착수.** 아래는 자리와 착수 조건이다.\n"),
        code(ANCHOR),
        md("""## 왜 아직 없는가

`gm/latent.py` 에 UMAP 공간이 없다. PCA·AE 와 달리 UMAP 은 **역변환이 없다.**
그래서 `umap.inverse_transform` 을 수만 번 호출해 (z, 이미지) 학습쌍을 만들고,
그걸 흉내내는 근사 디코더를 따로 학습시켜야 한다.

| 단계 | 과거 실측 (MNIST) |
|---|---|
| UMAP fit | 95s |
| 디코더 학습쌍 생성 (`inverse_transform` 66,000회) | **3,480s** |
| 디코더 학습 | 180s |
| **합계** | **약 1시간** |

기계는 `../scripts/gen_decoder_pairs_parallel.py` 와 `../scripts/train_decoder_v2_kl.py`
에 있다. `gm.latent.LatentSpace` 와 같은 인터페이스(`encode`/`decode`/`shape`)로
감싸면 나머지 파이프라인은 그대로 돈다.

## 착수 전에 이미 알고 있는 것

과거 측정에서 UMAP 2D 의 **복원 천장**은 이랬다.

| 데이터셋 | UMAP 2D 복원 천장 |
|---|---|
| MNIST | 92.8% |
| Fashion-MNIST | 65.9% |
| CIFAR-10 | **12.5%** |

이 노트북의 `kind=recon` 줄이 그 자리에 들어간다. **천장이 낮으면 생성 결과도 거기서
멈춘다.** 특히 CIFAR 12.5% 는 무작위(10%)와 거의 같다.

그래도 재는 이유는 **이 표의 빈칸을 추측으로 채우지 않기 위해서**다. 나오는 대로 적는다.
천장을 넘기려고 손잡이를 돌리지 않는다."""),
        md(UMAP_CEIL_MD),
        code(CELL_UMAP_TABLE),
        md(UMAP_READ_MD),
        md("## 생성 결과 (있으면 표시)"),
        code('u = d[d.space_kind == "umap"]\n'
             'if u.empty:\n'
             '    print("UMAP 결과 없음 — 아직 돌리지 않았다.")\n'
             'else:\n'
             '    display(L.fmt(L.summary_table(d, ["umap", "pixel"])))\n'
             '    L.plot_overall(d, ["umap", "pixel"])\n'
             '    for ds in L.DS_ORDER:\n'
             '        L.plot_per_class(d, ds, ["umap", "pixel"])\n'
             '    L.verdict(d, ["umap"], "UMAP 2D")'),
    ]
    return notebook(cells)


SPEC = {
    "report_ceilings.ipynb": ceilings_report(),
    "report_baseline.ipynb": space_report(
        "pixel", ["pixel"], "report_baseline — 픽셀 기준선",
        "축소 없이 원본 공간에서 직접 생성한 결과. 다른 모든 표현공간은 이 줄과 비교된다.\n\n"
        "워크숍 플로우의 02 단계를 **비워둔** 대조군이다."),
    "report_pca.ipynb": space_report(
        "pca", ["pca", "gpca"], "report_pca — PCA (선형 압축)",
        "02 단계를 **PCA** 로 채운 결과. 역변환이 정확한 행렬곱이라 "
        "'복원은 되는데 생성이 되는가' 를 가장 깨끗하게 가르는 대조군이다."),
    "report_ae.ipynb": space_report(
        "ae", ["latent"], "report_ae — Autoencoder (비선형 압축)",
        "02 단계를 **AE** 로 채운 결과. 인코더가 잠재를 주고 디코더가 딸려 나오므로 "
        "UMAP 과 달리 별도 디코더 학습이 필요 없다."),
    "report_umap.ipynb": umap_report(),
    "report_final.ipynb": final_report(),
}

if __name__ == "__main__":
    for name, nb in SPEC.items():
        p = os.path.join(HERE, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1); f.write("\n")
        print("작성:", name, f"({len(nb['cells'])} cells)")
