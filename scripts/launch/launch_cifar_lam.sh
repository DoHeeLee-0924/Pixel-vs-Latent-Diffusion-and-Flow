#!/usr/bin/env bash
# λ(center guidance) 검정: MNIST/Fashion 에서 결정적이었던 λ=6 이 CIFAR 에서도 그런가.
# ★ 픽셀에도 건다. MNIST 프로토콜은 잠재에만 걸었지만, λ 가 양쪽 다 올려주면
#   그건 "잠재의 이점" 이 아니라 "그냥 도움되는 정규화" 다. 그 대조군이 없었다.
set -u; cd /home/ldh3122/SCLAB_2026FW
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"; mkdir -p logs
GPU=${GPU:-1}
run(){ local NAME=$1; shift
  echo "[RUN ] $NAME $(date +%H:%M:%S)"
  env CUDA_VISIBLE_DEVICES=$GPU BASE=128 ATTN=1 OMP_NUM_THREADS=4 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY -u scripts/run_cifar_curve.py "$@" --div-marks 20000,40000 --div-n 200 \
      > "logs/lam_${NAME}.log" 2>&1
  echo "[DONE] $NAME $(date +%H:%M:%S)"
}
run lat16x16x8nd2_lam6 --which latent --ae-ch 8 --ae-hw 12 --nd 2 --lam 6
run pixel_lam6         --which pixel --lam 6
echo "=== λ 검정 완료 $(date +%H:%M:%S) ==="
