#!/usr/bin/env bash
set -e

run_6gpu() {
    local MODE=$1
    local PORT=$2
    local LOG="${MODE}_6gpu_equal_mic.log"
    echo "============================================================" | tee -a queue_6gpu.log
    echo "[$(date '+%F %T')] Starting $MODE on 6 GPUs (2,3,4,5,6,7) | batch=6, lr=3e-4" | tee -a queue_6gpu.log
    echo "============================================================" | tee -a queue_6gpu.log

    CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 PYTHONPATH=. \
      torchrun --nproc_per_node=6 --master_port=$PORT \
      run_slide_exps_ddp.py \
      --exp_mode "$MODE" \
      --mic_weight equal \
      --n_train 10000 --n_val 2000 --n_test 2000 \
      --epochs 5 --accum_steps 1 --lr 3e-4 --max_groups 3 \
      > "$LOG" 2>&1

    echo "[$(date '+%F %T')] Finished $MODE!" | tee -a queue_6gpu.log
    sleep 10
}

> queue_6gpu.log
run_6gpu "exp2_full_ft" 29540
run_6gpu "exp3_lora_ft" 29541
run_6gpu "exp4_lora_f"  29542
echo "[$(date '+%F %T')] ALL 6-GPU EXPERIMENTS COMPLETED!" | tee -a queue_6gpu.log
