#!/usr/bin/env bash
echo "[$(date '+%F %T')] [Queued] exp5_v3_full_ft waiting for queue_6gpu_seq.sh to finish..." | tee -a queue_6gpu.log
while pgrep -f "queue_6gpu_seq.sh" > /dev/null; do sleep 30; done
sleep 15
echo "============================================================" | tee -a queue_6gpu.log
echo "[$(date '+%F %T')] Starting exp5_v3_full_ft (TSE_V3 Full Unfreeze + Equal Mic) on 6 GPUs (2..7)" | tee -a queue_6gpu.log
echo "============================================================" | tee -a queue_6gpu.log
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 PYTHONPATH=. torchrun --nproc_per_node=6 --master_port=29545 run_exp5_v3_ddp.py > exp5_v3_full_ft_6gpu_equal_mic.log 2>&1
echo "[$(date '+%F %T')] Finished exp5_v3_full_ft! ALL 5 EXPERIMENTS DONE!" | tee -a queue_6gpu.log
