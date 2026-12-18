#!/usr/bin/env bash
trap '' HUP
set -e

echo "============================================================" | tee -a queue_6gpu.log
echo "[$(date '+%F %T')] [RESUME] exp3_lora_ft (Ep 4..5) on 6 GPUs (2..7)" | tee -a queue_6gpu.log
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 PYTHONPATH=. torchrun --nproc_per_node=6 --master_port=29541 resume_exp3_ddp.py >> exp3_lora_ft_6gpu_equal_mic.log 2>&1
echo "[$(date '+%F %T')] Finished exp3_lora_ft!" | tee -a queue_6gpu.log
sleep 10

echo "============================================================" | tee -a queue_6gpu.log
echo "[$(date '+%F %T')] Starting exp4_lora_f on 6 GPUs (2..7)" | tee -a queue_6gpu.log
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 PYTHONPATH=. torchrun --nproc_per_node=6 --master_port=29542 run_slide_exps_ddp.py --exp_mode exp4_lora_f --mic_weight equal --n_train 10000 --n_val 2000 --n_test 2000 --epochs 5 --accum_steps 1 --lr 3e-4 --max_groups 3 > exp4_lora_f_6gpu_equal_mic.log 2>&1
echo "[$(date '+%F %T')] Finished exp4_lora_f!" | tee -a queue_6gpu.log
sleep 10

echo "============================================================" | tee -a queue_6gpu.log
echo "[$(date '+%F %T')] Starting exp5_v3_full_ft on 6 GPUs (2..7)" | tee -a queue_6gpu.log
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 PYTHONPATH=. torchrun --nproc_per_node=6 --master_port=29545 run_exp5_v3_ddp.py > exp5_v3_full_ft_6gpu_equal_mic.log 2>&1
echo "[$(date '+%F %T')] ALL EXPERIMENTS (1..5) COMPLETED!" | tee -a queue_6gpu.log
