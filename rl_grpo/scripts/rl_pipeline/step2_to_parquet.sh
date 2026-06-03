#!/usr/bin/env bash
# ============================================================
# step2_to_parquet.sh - Phase 2: 转换过滤数据为 Parquet (binary格式)
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/config.sh"

LOG_FILE="${LOG_DIR}/step2_to_parquet.log"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Step 2] 转换 Parquet (binary: Answer true/false)"
echo "  Input: $FILTER_OUTPUT"
echo "  Output: ${PARQUET_PREFIX}_train/val.parquet"
echo "  Log: $LOG_FILE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

exec > >(tee -a "$LOG_FILE") 2>&1

if [ ! -f "$FILTER_OUTPUT" ]; then
    echo "[ERROR] Filter output not found: $FILTER_OUTPUT"
    echo "  Run step1_filter.sh first."
    exit 1
fi

PHASE_START=$(date +%s)

cd ${PROJECT_ROOT}/scripts
python 01_preprocess_to_parquet.py \
  --json_in "$FILTER_OUTPUT" \
  --parquet_out "$PARQUET_PREFIX" \
  --data_source ranking_binary \
  --ability ranking \
  --instruction_role user \
  --train_ratio 0.95 \
  --print_schema

PHASE_END=$(date +%s)
echo ""
echo "[Step2] Duration: $(( (PHASE_END - PHASE_START) )) sec"
echo "[Step2] Output:"
echo "  ${PARQUET_PREFIX}_train.parquet"
echo "  ${PARQUET_PREFIX}_val.parquet"
