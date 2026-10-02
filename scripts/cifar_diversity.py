#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CIFAR 생성물 다양성 지표 — ViT 특징공간(768차원) 기준.

왜 이 공간인가
--------------
MNIST/Fashion 은 UMAP 2차원이 픽셀·잠재 양쪽이 공유하는 유일한 공간이라 거기서 쟀다
(`run_final_eval.diversity`). CIFAR 에는 그런 공유 저차원 공간이 없다.
대신 **양쪽이 이미 채점에 쓰는 ViT-SWAG 특징공간**이 있고, 이게 공유 공간이다.
정확도와 같은 자에서 다양성을 재므로 둘을 같은 표에 놓을 수 있다.

왜 필요한가
-----------
CFG w 를 올리면 "가장 그 클래스다운 표본"만 나온다. 실제로 w=5 에서
픽셀 96.8% > 실제 사진 93.0%, 잠재 8x8x8 82.4% > 복원 천장 75.0% 로
**정확도가 천장을 넘었다.** 정확도만으로는 순위를 매길 수 없다는 뜻이다.

지표
----
  coverage  : 실제 표본 중 "근처에 생성물이 있는" 비율 (Naeem et al. 2020)
              → `run_final_eval.diversity` 의 두 번째 반환값과 같은 정의
  recall    : 실제 표본이 생성 분포 안에 들어오는 비율
  precision : 생성물이 실제 분포 안에 있는 비율 (품질 쪽)
  density   : precision 의 밀도 가중판. 1.0 이 실제 데이터 수준
  spread    : 분포 퍼짐 비율. 실제 대비 1.0 이 동일. UMAP 때의 cov_area_ratio 대응
              (768차원에서 det 은 언더플로하므로 실제 데이터로 PCA-32 후 기하평균 std 비)

★ 표본수를 맞춰야 한다. NN 반경 기반 지표는 표본수에 편향된다
  (PROJECT_MAP §3 "측정 프로토콜 교정" 과 같은 이유). real/gen 개수를 같게 쓴다.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def _knn_radius(F, k):
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(F).kneighbors(F)
    return d[:, k]


def prdc(real, gen, k=5):
    """Naeem et al. 2020. real/gen 은 같은 개수여야 한다."""
    assert len(real) == len(gen), f"표본수 불일치 {len(real)} vs {len(gen)}"
    r_rad = _knn_radius(real, k)
    g_rad = _knn_radius(gen, k)
    D = np.linalg.norm(real[:, None, :] - gen[None, :, :], axis=2)   # [real, gen]
    inside = D <= r_rad[:, None]                    # gen_j 가 real_i 의 공 안에 있나
    precision = float(inside.any(axis=0).mean())    # 각 gen 이 어떤 real 공에든
    density = float(inside.sum(axis=0).mean() / k)
    coverage = float(inside.any(axis=1).mean())     # 각 real 공에 gen 이 하나라도
    recall = float((D <= g_rad[None, :]).any(axis=1).mean())
    return dict(precision=precision, recall=recall, density=density, coverage=coverage)


def spread_ratio(real, gen, dim=32):
    """실제 데이터로 PCA-32 를 잡고, 그 공간에서 퍼짐의 기하평균 비율."""
    p = PCA(n_components=min(dim, len(real) - 1)).fit(real)
    a, b = p.transform(real), p.transform(gen)
    sr = b.std(0) / np.maximum(a.std(0), 1e-12)
    return float(np.exp(np.mean(np.log(np.maximum(sr, 1e-12)))))


def nn_selfdist(gen):
    """생성물끼리의 최근접거리 평균. 모드붕괴면 0 에 가까워진다."""
    d, _ = NearestNeighbors(n_neighbors=2).fit(gen).kneighbors(gen)
    return float(d[:, 1].mean())


def evaluate(real_f, gen_f, k=5):
    """클래스 하나에 대한 전체 지표."""
    m = prdc(real_f, gen_f, k)
    m["spread"] = spread_ratio(real_f, gen_f)
    m["gen_nn_dist"] = nn_selfdist(gen_f)
    m["real_nn_dist"] = nn_selfdist(real_f)
    return m
