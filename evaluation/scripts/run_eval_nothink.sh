#!/usr/bin/env bash
# ============================================================
# run_eval_nothink.sh — Direct Scoring (noCoT)
#
# Used for: zero-shot noCoT, SFT noCoT, scaling-{10k,100k,200k}-nocot.
# Reads the "tf_nothink_${dataset}_yesno_only" input directory,
# parses logits of true/false at the token immediately following
# "Answer:".
#
# Prerequisite:
#   - vLLM server running at $API_BASE  (start_vllm_server.sh)
#   - $INPUT_ROOT contains tf_nothink_{DL,BRIGHT}_yesno_only
#
# Usage:
#   bash run_eval_nothink.sh <save_name> <DL|BRIGHT>
# ============================================================
set -euo pipefail

SAVE_NAME=${1:?"argv1: save_name (used as result subdir)"}
DATASET=${2:?"argv2: DL or BRIGHT"}

PORT=${PORT:-8118}
API_BASE=${API_BASE:-http://localhost:${PORT}/v1}
API_KEY=${API_KEY:-any-string}
MODEL_NAME=${MODEL_NAME:?"set MODEL_NAME=/path/to/sft_ckpt (the same path used by start_vllm_server.sh)"}

INPUT_ROOT=${INPUT_ROOT:-./input}
RESULT_ROOT=${RESULT_ROOT:-./main_result}
LOG_DIR=${LOG_DIR:-./logs}
mkdir -p "$LOG_DIR" "$RESULT_ROOT"

INPUT_DIR="${INPUT_ROOT}/tf_nothink_${DATASET}_yesno_only"
RESULT_DIR="${RESULT_ROOT}/${SAVE_NAME}"

python src/run_eval.py \
  --model_name      "$MODEL_NAME" \
  --api_key         "$API_KEY" \
  --api_base        "$API_BASE" \
  --input_dir       "$INPUT_DIR" \
  --result_dir      "$RESULT_DIR" \
  --max_new_tokens_init 8192 \
  --think_mode      false \
  --reasoning_model true \
  --temperature     0.0 \
  --debug           false \
  > "${LOG_DIR}/${DATASET}_${SAVE_NAME}_nothink.log" 2>&1
