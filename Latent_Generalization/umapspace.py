#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UMAP 표현공간 — **본체는 `Generate_Model/gm/umap_space.py` 로 옮겼다** (2026-10-02).

생성 경로(train_baseline.py · eval_baseline.py)에서도 써야 해서 다른 공간들과 같은
자리(`gm/`)에 두었다. 이 파일은 기존 임포트를 깨지 않기 위한 재수출이다.

옮기면서 바뀐 것 하나: `shape` 이 `(k,)` → **`(k,1,1)`**.
`gm/backbone.py` 가 HW==1 을 보고 MLP 백본을 고르고 `gm/mlp.py` 가 (B,C,1,1) 을
받기 때문이다. 전역 PCA 와 같은 규약이다. encode/decode 가 그에 맞춰 조정됐다.
캐시(`cache/`, reducer 하나가 800MB)는 이 폴더를 그대로 쓴다.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Generate_Model"))

from gm.umap_space import (  # noqa: E402,F401
    CACHE, UMAPSpace, _Decoder, _Fourier, _fit_umap, get_umap_space,
)
