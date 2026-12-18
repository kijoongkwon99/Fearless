#!/usr/bin/env bash
set -u

EXP1_PID=2234739
echo "[$(date '+%F %T')] Waiting for Exp 1 (PID: ${EXP1_PID}) to finish..."

while kill -0 "${EXP1_PID}" 2>/dev/null; do
    sleep 30
done

echo "[$(date '+%F %T')] Exp 1 finished! Cooling down GPUs for 10s..."
sleep 10

run_exp() {
    local MODE=$1
    local PORT=$2
    local LR=$3
    local LOG_FILE="${MODE}_equal_mic.log"

    echo "============================================================"
    echo "[$(date '+%F %T')] Starting ${MODE} (lr=${LR}, GPUs=6,7)"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES=6,7 PYTHONPATH=. \
      torchrun --nproc_per_node=2 --master_port="${PORT}" \
      run_slide_exps_ddp.py \
      --exp_mode "${MODE}" \
      --mic_weight equal \
      --n_train 10000 --n_val 2000 --n_test 2000 \
      --epochs 5 --accum_steps 2 --lr "${LR}" --max_groups 3 \
      > "${LOG_FILE}" 2>&1

    local STATUS=$?
    echo "[$(date '+%F %T')] Finished ${MODE} with exit code ${STATUS}"
    sleep 10
}

# 실험 2: 6개 FA 블록 전체 해동 (Full Finetuning)
run_exp "exp2_full_ft" 29524 2e-4

# 실험 3: 6개 FA 블록 F + T 모듈 LoRA 장착
run_exp "exp3_lora_ft" 29525 2e-4

# 실험 4: 6개 FA 블록 F 모듈만 LoRA 장착
run_exp "exp4_lora_f"  29526 2e-4

echo "[$(date '+%F %T')] ALL EXPERIMENTS (Exp 1 ~ Exp 4) COMPLETED!"
