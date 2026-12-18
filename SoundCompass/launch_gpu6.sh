#!/bin/bash
set -eo pipefail
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}

for EXP in exp2_fullft_10ep exp5_sedgate_10ep; do
    echo "=== [$(date '+%F %T')] GPU 6 START $EXP (10ep, BF16, accum=6) ==="
    CUDA_VISIBLE_DEVICES=6 $PY -u run_final_ablation_10ep_ddp.py \
        --exp "$EXP" --epochs 10 --accum 6 \
        2>&1 | tee "logs_final_10ep/${EXP}.log"
    echo "=== [$(date '+%F %T')] GPU 6 FINISHED $EXP ==="
done
