#!/usr/bin/env bash
while ps -p 2484956 > /dev/null 2>&1; do
    sleep 20
done
echo "=== [TSE_V2 평가 완료! 8-GPU TSE_V3 DDP 학습을 시작합니다] ===" > train_v3_ddp.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH=.
torchrun --nproc_per_node=8 --master_port=29505 train_v3_ddp.py --n_train 15000 --n_val 2000 --n_test 2000 --epochs 6 --lr 2.5e-4 >> train_v3_ddp.log 2>&1
