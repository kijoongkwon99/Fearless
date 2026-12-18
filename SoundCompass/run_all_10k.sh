#!/bin/bash
export PYTHONPATH=.

echo "======================================================================"
echo "[Exp 1/3] Starting: full mode + Unfreeze last 2 FA blocks (ufa2)"
echo " - Init from: ../ckpts/tse_obj_splitter_full_ufa0_tr10000/best.ckpt"
echo "======================================================================"
python -u train_obj_splitter.py \
  --loss_mode full --unfreeze_fa 2 --lr 1.5e-4 \
  --init_ckpt ../ckpts/tse_obj_splitter_full_ufa0_tr10000/best.ckpt \
  --n_train 10000 --n_val 2000 --n_test 2000 --epochs 5

echo "======================================================================"
echo "[Exp 2/3] Starting: audio_only mode (ufa0)"
echo " - Init from: ../ckpts/tse_sphe_harm_sed/last.ckpt"
echo "======================================================================"
python -u train_obj_splitter.py \
  --loss_mode audio_only --unfreeze_fa 0 --lr 4e-4 \
  --init_ckpt ../ckpts/tse_sphe_harm_sed/last.ckpt \
  --n_train 10000 --n_val 2000 --n_test 2000 --epochs 5

echo "======================================================================"
echo "[Exp 3/3] Starting: audio_sed mode (ufa0)"
echo " - Init from: ../ckpts/tse_sphe_harm_sed/last.ckpt"
echo "======================================================================"
python -u train_obj_splitter.py \
  --loss_mode audio_sed --unfreeze_fa 0 --lr 4e-4 \
  --init_ckpt ../ckpts/tse_sphe_harm_sed/last.ckpt \
  --n_train 10000 --n_val 2000 --n_test 2000 --epochs 5

echo "======================================================================"
echo "ALL 3 EXPERIMENTS COMPLETED SUCCESSFULLY!"
echo "======================================================================"
