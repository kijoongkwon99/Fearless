#!/usr/bin/env bash
trap '' HUP
set -e
export CUDA_VISIBLE_DEVICES=6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "============================================================" | tee -a queue_gpu67.log
echo "[$(date '+%F %T')] [RESTART] exp5_v3_full_ft (Ckpt Enabled, 4 Ep) strictly on GPUs 6,7" | tee -a queue_gpu67.log
CUDA_VISIBLE_DEVICES=6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
  torchrun --nproc_per_node=2 --master_port=29569 run_exp5_v3_2gpu.py > exp5_v3_full_ft_gpu67.log 2>&1
echo "[$(date '+%F %T')] ALL 5 EXPERIMENTS COMPLETED ON GPUs 6,7!" | tee -a queue_gpu67.log
