#!/usr/bin/env bash
# ============================================================
# step1_filter.sh - Phase 1: 采样过滤
#
# 用法:
#   单机: bash step1_filter.sh
#   多机切片: bash step1_filter.sh --shard 0/4   (本机跑第0片,共4片)
#             bash step1_filter.sh --shard 1/4
#             ...
#   合并切片: bash step1_filter.sh --merge 4     (合并4个shard)
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# 解析参数
SHARD_MODE=false
MERGE_MODE=false
SHARD_ID=0
SHARD_TOTAL=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --shard)
            SHARD_MODE=true
            IFS='/' read -r SHARD_ID SHARD_TOTAL <<< "$2"
            shift 2
            ;;
        --merge)
            MERGE_MODE=true
            SHARD_TOTAL=$2
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ==================== 合并模式 ====================
if [ "$MERGE_MODE" = true ]; then
    echo "[Step1-Merge] Merging $SHARD_TOTAL shards..."

    python3 -c "
import json, os, sys

shard_total = int('$SHARD_TOTAL')
output_dir = '$FILTER_OUTPUT_DIR'
model_short = '$MODEL_SHORT'

merged_filtered = []
merged_correct = []

for i in range(shard_total):
    shard_file = f'{output_dir}/{model_short}_filtered_shard{i}.json'
    correct_file = f'{output_dir}/{model_short}_correct_samples_shard{i}.json'

    if not os.path.exists(shard_file):
        print(f'[WARN] Missing shard: {shard_file}')
        continue

    with open(shard_file, 'r') as f:
        data = json.load(f)
        merged_filtered.extend(data)
        print(f'  Shard {i}: {len(data)} filtered')

    if os.path.exists(correct_file):
        with open(correct_file, 'r') as f:
            merged_correct.extend(json.load(f))

output_path = '$FILTER_OUTPUT'
correct_path = '$CORRECT_SAMPLES'

with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(merged_filtered, f, indent=2, ensure_ascii=False)
print(f'\n[Merge] Total filtered: {len(merged_filtered)} -> {output_path}')

with open(correct_path, 'w', encoding='utf-8') as f:
    json.dump(merged_correct, f, indent=2, ensure_ascii=False)
print(f'[Merge] Total correct samples: {len(merged_correct)} -> {correct_path}')
"
    echo "[Step1-Merge] Done."
    exit 0
fi

# ==================== 过滤模式 (单机 or shard) ====================
if [ "$SHARD_MODE" = true ]; then
    LOG_FILE="${LOG_DIR}/step1_filter_shard${SHARD_ID}.log"
    SHARD_FILTER_OUTPUT="${FILTER_OUTPUT_DIR}/${MODEL_SHORT}_filtered_shard${SHARD_ID}.json"
    SHARD_CORRECT="${FILTER_OUTPUT_DIR}/${MODEL_SHORT}_correct_samples_shard${SHARD_ID}.json"
    echo "[Step1] Shard mode: $SHARD_ID / $SHARD_TOTAL"
else
    LOG_FILE="${LOG_DIR}/step1_filter.log"
    SHARD_FILTER_OUTPUT="$FILTER_OUTPUT"
    SHARD_CORRECT="$CORRECT_SAMPLES"
    echo "[Step1] Single machine mode"
fi

export SHARD_ID SHARD_TOTAL SHARD_FILTER_OUTPUT SHARD_CORRECT

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Step 1] 采样过滤 (vLLM batch inference)"
echo "  Model: $MODEL_PATH"
echo "  Data: $RAW_DATA_PATH"
echo "  N_SAMPLES=$N_SAMPLES, MIN=$MIN_CORRECT, MAX=$MAX_CORRECT"
echo "  Shard: $SHARD_ID / $SHARD_TOTAL"
echo "  Log: $LOG_FILE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

exec > >(tee -a "$LOG_FILE") 2>&1

PHASE_START=$(date +%s)

CUDA_VISIBLE_DEVICES=$FILTER_GPUS python3 "$SCRIPT_DIR/step1_filter_worker.py"

PHASE_END=$(date +%s)
echo ""
echo "[Step1] Duration: $(( (PHASE_END - PHASE_START) / 60 )) min"
