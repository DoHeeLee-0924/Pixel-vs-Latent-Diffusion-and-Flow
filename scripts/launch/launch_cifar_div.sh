#!/usr/bin/env bash
# CIFAR 시간-정확도 곡선 + 다양성. CFG w 를 올리면 정확도가 천장을 넘는데,
# 그 대가가 다양성이므로 같은 표에 놓아야 순위를 매길 수 있다.
set -u; cd /home/ldh3122/SCLAB_2026FW
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"; mkdir -p logs
GPU=${GPU:-1}
run(){ local NAME=$1; shift
  echo "[RUN ] $NAME $(date +%H:%M:%S)"
  env CUDA_VISIBLE_DEVICES=$GPU BASE=128 ATTN=1 OMP_NUM_THREADS=8 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY -u scripts/run_cifar_curve.py "$@" --div-marks 20000,40000 --div-n 200 \
      > "logs/div_${NAME}.log" 2>&1
  echo "[DONE] $NAME $(date +%H:%M:%S)"
}
run pixel         --which pixel
run lat16x16x8nd2 --which latent --ae-ch 8 --ae-hw 12 --nd 2
run lat16x16x8nd1 --which latent --ae-ch 8 --ae-hw 12
run lat8x8x8      --which latent --ae-ch 8 --ae-hw 8 --nd 2
echo "=== 다양성 포함 곡선 완료 $(date +%H:%M:%S) ==="
