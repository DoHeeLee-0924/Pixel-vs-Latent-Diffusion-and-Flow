#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UMAP 디코더 학습쌍을 멀티프로세스로 생성한다.

배경
----
`umap.UMAP.inverse_transform` 은 내부적으로 `optimize_layout_inverse` 를 호출하는데,
이 함수에는 `parallel` 인자가 아예 없고 numba 병렬 데코레이터도 붙어있지 않다.
즉 **한 번의 호출은 어떤 설정으로도 코어 1개만 쓴다.**
(`n_jobs`, `NUMBA_NUM_THREADS`, `random_state` 전부 무관)

리눅스 CFS 는 runnable 스레드 수에 비례해 CPU 를 배분하므로,
코어를 더 쓰는 유일한 방법은 **프로세스를 여러 개 띄우는 것**이다.

주의
----
- 노트북 커널이 만드는 `chunk_*.npz` 와 충돌하지 않도록 `pchunk_*.npz` 로 저장한다.
  (노트북의 `existing_chunks()` 는 `*.npz` 를 모두 읽도록 수정되어 있다)
- 이미 포화된 공용 서버이므로 WORKERS 를 무리하게 올리지 말 것.
  본인의 백그라운드 실험 2개도 같은 CPU 를 나눠 쓴다.
- 워커로 쪼개면 `inverse_transform` 호출 묶음이 작아져 출력값이 달라진다.
  (측정된 구성 의존성: 같은 점이라도 묶음이 다르면 예측 2% 가 뒤집힘)
  학습쌍 용도로는 허용 가능하다고 판단했으나, 평가 기준값 계산에는 쓰지 말 것.

사용법
------
    python3 -u gen_decoder_pairs_parallel.py --target 60000 --workers 8
    python3 -u gen_decoder_pairs_parallel.py --status
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/ 상위 = 프로젝트 루트
SAVE_PATH = os.path.join(PROJECT_ROOT, "saved_models")
PAIR_DIR = os.path.join(PROJECT_ROOT, "eval_cache", "umap_decoder_pairs")
UMAP_MODEL_PATH = os.path.join(SAVE_PATH, "umap_model.joblib")

# 노트북(2026.08.06_umap_decoder_gpu.ipynb)의 샘플링 구성과 동일하게 유지할 것
MIX_NEAR_REAL = 0.45      # 실제 점 + 노이즈  → 클러스터 내부
MIX_INTERPOLATE = 0.35    # 중심 간 보간      → 경계 영역
MIX_UNIFORM = 0.20        # 확장 박스 균등    → 희소 영역

_umap = None
_Z = None
_centroids = None
_lo = _hi = _std = None


def _init_worker():
    """워커당 1회만 UMAP 모델(651MB)을 로드한다."""
    global _umap, _Z, _centroids, _lo, _hi, _std
    import joblib
    import umap  # noqa: F401  (역직렬화에 필요)

    _umap = joblib.load(UMAP_MODEL_PATH)
    _Z = np.load(os.path.join(SAVE_PATH, "Z_train.npy"))
    y = np.load(os.path.join(SAVE_PATH, "y_train.npy"))
    _centroids = np.stack([_Z[y == d].mean(axis=0) for d in range(10)])
    _lo, _hi = _Z.min(axis=0), _Z.max(axis=0)
    _std = _Z.std(axis=0)


def _sample_latents(n, rng):
    n_near = int(n * MIX_NEAR_REAL)
    n_interp = int(n * MIX_INTERPOLATE)
    n_unif = n - n_near - n_interp

    idx = rng.choice(len(_Z), n_near, replace=True)
    near = _Z[idx] + rng.normal(0, _std * 0.05, size=(n_near, _Z.shape[1]))

    a = rng.integers(0, 10, n_interp)
    b = rng.integers(0, 10, n_interp)
    t = rng.uniform(-0.15, 1.15, size=(n_interp, 1))
    interp = _centroids[a] * (1 - t) + _centroids[b] * t
    interp = interp + rng.normal(0, _std * 0.10, size=(n_interp, _Z.shape[1]))

    pad = (_hi - _lo) * 0.10
    unif = rng.uniform(_lo - pad, _hi + pad, size=(n_unif, _Z.shape[1]))

    out = np.concatenate([near, interp, unif], axis=0)
    rng.shuffle(out)
    return out.astype(np.float32)


def _task(job):
    """워커 1개가 처리하는 작업 단위: 샘플링 -> inverse_transform -> 저장."""
    tag, n, seed = job
    out_path = os.path.join(PAIR_DIR, f"pchunk_{tag:05d}.npz")
    if os.path.exists(out_path):          # 재실행 시 건너뜀
        return tag, n, 0.0, True

    rng = np.random.default_rng(seed)
    z = _sample_latents(n, rng)
    t0 = time.time()
    x = np.clip(_umap.inverse_transform(z), 0, 1).astype(np.float32)
    dt = time.time() - t0

    tmp = out_path + ".tmp.npz"           # 원자적 저장 (중단 시 깨진 파일 방지)
    np.savez_compressed(tmp, z=z, x=x)
    os.replace(tmp, out_path)
    return tag, n, dt, False


def count_pairs():
    total = 0
    for f in sorted(glob.glob(os.path.join(PAIR_DIR, "*.npz"))):
        try:
            with np.load(f) as d:
                total += len(d["z"])
        except Exception:
            pass
    return total


def next_tag():
    tags = [
        int(os.path.basename(f)[7:12])
        for f in glob.glob(os.path.join(PAIR_DIR, "pchunk_*.npz"))
    ]
    return max(tags) + 1 if tags else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=60000, help="총 학습쌍 목표치")
    ap.add_argument("--workers", type=int, default=8, help="동시 프로세스 수")
    ap.add_argument("--batch", type=int, default=1000, help="작업 1건당 샘플 수")
    ap.add_argument("--seed", type=int, default=90806)
    ap.add_argument("--status", action="store_true", help="현황만 출력")
    a = ap.parse_args()

    os.makedirs(PAIR_DIR, exist_ok=True)
    have = count_pairs()

    if a.status:
        n_c = len(glob.glob(os.path.join(PAIR_DIR, "chunk_*.npz")))
        n_p = len(glob.glob(os.path.join(PAIR_DIR, "pchunk_*.npz")))
        print(f"학습쌍 {have}개 (노트북 chunk {n_c}개 / 병렬 pchunk {n_p}개)")
        return

    need = a.target - have
    print(f"보유 {have} / 목표 {a.target} → 추가 생성 {max(need, 0)}")
    if need <= 0:
        print("이미 충분합니다.")
        return

    n_jobs = (need + a.batch - 1) // a.batch
    start = next_tag()
    jobs = [
        (start + i, min(a.batch, need - i * a.batch), a.seed + start + i)
        for i in range(n_jobs)
    ]
    print(f"워커 {a.workers}개 | 작업 {len(jobs)}건 x 최대 {a.batch}샘플\n")

    t_start = time.time()
    done_pairs = 0
    rates = []

    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker) as ex:
        futs = {ex.submit(_task, j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            tag, n, dt, skipped = fut.result()
            done_pairs += n
            elapsed = time.time() - t_start
            overall = done_pairs / max(elapsed, 1e-9)
            if not skipped:
                rates.append(n / max(dt, 1e-9))
            remain = (need - done_pairs) / max(overall, 1e-9)
            print(
                f"  [{k}/{len(jobs)}] pchunk_{tag:05d} +{n}"
                f"{' (skip)' if skipped else f'  워커내 {n/max(dt,1e-9):.2f}/s'}"
                f"  | 전체 {overall:.2f}/s  누적 {have+done_pairs}"
                f"  남은시간 약 {remain/60:.0f}분",
                flush=True,
            )

    total_time = time.time() - t_start
    print(f"\n완료: {done_pairs}쌍 / {total_time/60:.1f}분")
    print(f"  전체 처리율 {done_pairs/total_time:.2f} 샘플/초")
    if rates:
        print(f"  워커 1개 평균 {np.mean(rates):.2f} 샘플/초"
              f"  → 병렬 이득 약 {done_pairs/total_time/np.mean(rates):.1f}배")
    print(f"  총 보유: {count_pairs()}쌍")


if __name__ == "__main__":
    main()
