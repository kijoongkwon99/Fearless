#!/bin/bash
set -eo pipefail
export OMP_NUM_THREADS=4
TORCHRUN=${TORCHRUN:-torchrun}

for EXP in exp2_fullft_10ep exp5_nocsi_10ep exp5_full_10ep exp5_sedgate_10ep; do
    echo "============================================================"
    echo "[$(date '+%F %T')] START $EXP (10 epochs, GPU 6,7)"
    echo "============================================================"
    CUDA_VISIBLE_DEVICES=6,7 $TORCHRUN --nproc_per_node=2 --master_port=29621 \
        run_final_ablation_10ep_ddp.py --exp "$EXP" --epochs 10 \
        2>&1 | tee "logs_final_10ep/${EXP}.log"
    echo "[$(date '+%F %T')] FINISHED $EXP"
done
echo "[$(date '+%F %T')] ALL 4 FINAL 10-EPOCH EXPERIMENTS COMPLETED!"
