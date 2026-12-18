#!/bin/bash
export PYTHONPATH=.
echo "=== [1/2] Running audio_only mode on 10k ==="
python -u train_obj_splitter.py --loss_mode audio_only --unfreeze_fa 0 --n_train 10000 --n_val 2000 --n_test 2000 --epochs 5
echo "=== [2/2] Running audio_sed mode on 10k ==="
python -u train_obj_splitter.py --loss_mode audio_sed --unfreeze_fa 0 --n_train 10000 --n_val 2000 --n_test 2000 --epochs 5
