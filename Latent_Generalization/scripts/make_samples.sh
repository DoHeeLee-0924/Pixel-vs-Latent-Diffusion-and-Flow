#!/bin/bash
# 생성 이미지 표본 추출 — UMAP 재학습·재평가가 끝난 뒤에 돈다.
cd /home/ldh3122/SCLAB_2026FW/Latent_Generalization
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
while ! (grep -q "^=== R 완료" logs/grid_R0.log 2>/dev/null && \
         grep -q "^=== R 완료" logs/grid_R1.log 2>/dev/null); do sleep 60; done
sleep 120   # 뒤따르는 UMAP 재평가가 GPU 를 비울 때까지
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=../Generate_Model/checkpoints
echo "=== 확산 ==="
$PY -u sample_grid.py $(sed "s|^|$CK/|;s|$|.pt|" scripts/_ck_diffusion.txt) --sampler ddpm --n 2000 --keep 8 --force
echo "=== 흐름 ==="
$PY -u sample_grid.py $(sed "s|^|$CK/|;s|$|.pt|" scripts/_ck_flow.txt) --sampler euler_sde --churn 0.760 --n 2000 --keep 8 --force
echo "=== 표본 추출 완료 $(date +%H:%M:%S) ==="
