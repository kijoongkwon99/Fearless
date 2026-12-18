#!/usr/bin/env bash
echo "================ [1. GPU 6,7 가동 현황 (0~5번 미사용 확인)] ================"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
echo -e "\n================ [2. GPU 6,7 순차 큐 타임라인] ================"
cat queue_gpu67.log 2>/dev/null
echo -e "\n================ [3. 현재 실행 로그 최신 줄] ================"
LATEST_LOG=$(ls -t exp4_lora_f_gpu67.log exp5_v3_full_ft_gpu67.log 2>/dev/null | head -n 1)
if [ -n "$LATEST_LOG" ]; then
    echo ">>> File: $LATEST_LOG"
    tr '\r' '\n' < "$LATEST_LOG" | grep -E "===|Epoch|VAL|Test Official|SLIDE TABLE|Error|Traceback" | tail -n 10
fi
echo -e "\n================ [4. 완료된 슬라이드 표 누적 결과] ================"
cat slide_experiments_equal_mic_report.md 2>/dev/null
