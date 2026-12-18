#!/usr/bin/env bash
trap '' HUP
set -e
export CUDA_VISIBLE_DEVICES=6,7

echo "============================================================" | tee -a queue_gpu67.log
echo "[$(date '+%F %T')] [RESUME] exp4_lora_f (Ep 2..5) strictly on GPUs 6,7" | tee -a queue_gpu67.log
CUDA_VISIBLE_DEVICES=6,7 PYTHONPATH=. torchrun --nproc_per_node=2 --master_port=29567 resume_exp4_2gpu.py >> exp4_lora_f_gpu67.log 2>&1
echo "[$(date '+%F %T')] Finished exp4_lora_f!" | tee -a queue_gpu67.log
sleep 10

echo "============================================================" | tee -a queue_gpu67.log
echo "[$(date '+%F %T')] Starting exp5_v3_full_ft strictly on GPUs 6,7" | tee -a queue_gpu67.log
CUDA_VISIBLE_DEVICES=6,7 PYTHONPATH=. torchrun --nproc_per_node=2 --master_port=29568 run_exp5_v3_2gpu.py > exp5_v3_full_ft_gpu67.log 2>&1
echo "[$(date '+%F %T')] ALL EXPERIMENTS COMPLETED ON GPUs 6,7!" | tee -a queue_gpu67.log
