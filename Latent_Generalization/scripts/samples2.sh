#!/bin/bash
cd /home/ldh3122/SCLAB_2026FW/Latent_Generalization
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=../Generate_Model/checkpoints
if [ "$2" = "diffusion" ]; then
  $PY -u sample_grid.py $(sed "s|^|$CK/|;s|$|.pt|" scripts/_ck_diffusion.txt) \
      --sampler ddpm --n 2000 --keep 12 --force
else
  $PY -u sample_grid.py $(sed "s|^|$CK/|;s|$|.pt|" scripts/_ck_flow.txt) \
      --sampler euler_sde --churn 0.760 --n 2000 --keep 12 --force
fi
echo "=== $2 표본 완료 $(date +%H:%M:%S) ==="
