#!/usr/bin/env bash
# CIFAR 시간-정확도 곡선: 고친 하니스(ddpm250+clamp+cfg@t934)로 픽셀 baseline 먼저.
set -u; cd /home/ldh3122/SCLAB_2026FW
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"; mkdir -p logs
GPU=${GPU:-1}
E="CUDA_VISIBLE_DEVICES=$GPU BASE=128 ATTN=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

run(){ local NAME=$1; shift
  echo "[RUN ] $NAME $(date +%H:%M:%S)"
  env CUDA_VISIBLE_DEVICES=$GPU BASE=128 ATTN=1 OMP_NUM_THREADS=8 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY -u scripts/run_cifar_curve.py "$@" > "logs/curve_${NAME}.log" 2>&1
  echo "[DONE] $NAME $(date +%H:%M:%S)  →  $(grep -c '^  step' logs/curve_${NAME}.log) 행"
}

# ① 픽셀 baseline — 이게 먼저 서야 비교가 성립한다
run pixel        --which pixel
# ② 잠재 16x16x8 기본(nd=1, 3.2M) — 싼 대신 용량이 1/4
run lat16x16x8   --which latent --ae-ch 8 --ae-hw 12
# ③ 잠재 16x16x8 용량맞춤(nd=2, 13.4M) — 픽셀과 파라미터 동일
run lat16x16x8nd2 --which latent --ae-ch 8 --ae-hw 12 --nd 2
# ④ 잠재 8x8x8 (6배 압축, 천장 75%) — 압축비 방향
run lat8x8x8     --which latent --ae-ch 8 --ae-hw 8 --nd 2
echo "=== 곡선 완료 $(date +%H:%M:%S) ==="
