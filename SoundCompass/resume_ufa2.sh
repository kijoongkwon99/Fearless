#!/bin/bash
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[Waiter] Waiting for run_loss_ablation_10k.sh (PID 2050857 -> audio_sed) to finish..."
while pgrep -f "run_loss_ablation_10k.sh" > /dev/null || ps -p 2050857 > /dev/null 2>&1; do
    sleep 60
done

echo "======================================================================"
echo "[Resume Exp 1] Resuming full_ufa2 from Epoch 1 best.ckpt (Remaining 4 Epochs + Test)"
echo "======================================================================"
python -u train_obj_splitter.py \
  --loss_mode full --unfreeze_fa 2 --lr 1.5e-4 --max_groups 2 \
  --init_ckpt ../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt \
  --n_train 10000 --n_val 2000 --n_test 2000 --epochs 4 >> train_all_10k.log 2>&1
