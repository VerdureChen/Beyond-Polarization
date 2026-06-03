#!/usr/bin/env bash
# ============================================================
# run_eval_thinkinput.sh — Decouple stage 2 (cascaded scorer)
#
# Used for: §4 Architectural Decoupling, second stage. Stage 1
# ("thinkonly") has already produced rationales which are pre-pended
# to the "input" field of each query-document jsonl record (see
# data_construction/merge_infer_input.py). This stage uses
# run_eval_think.py, which forces the rationale to be consumed as
# user input (rather than auto-generated) and only parses the score
# token.
#
# Prerequisite:
#   - vLLM server running at $API_BASE serving the stage-2 scorer
#   - $INPUT_ROOT contains the merged "input_with_think_{8B,14B,...}"
#     directory produced by merge_infer_input.py
#
# Usage:
#   INPUT_ROOT=./input_with_think_8B \
#   bash run_eval_thinkinput.sh <save_name> <DL|BRIGHT>
# ============================================================
set -euo pipefail

SAVE_NAME=${1:?"argv1: save_name"}
DATASET=${2:?"argv2: DL or BRIGHT"}

PORT=${PORT:-8118}
API_BASE=${API_BASE:-http://localhost:${PORT}/v1}
API_KEY=${API_KEY:-any-string}
MODEL_NAME=${MODEL_NAME:?"set MODEL_NAME=/path/to/stage2_scorer_ckpt"}

INPUT_ROOT=${INPUT_ROOT:-./input_with_think}
RESULT_ROOT=${RESULT_ROOT:-./main_result}
LOG_DIR=${LOG_DIR:-./logs}
mkdir -p "$LOG_DIR" "$RESULT_ROOT"

INPUT_DIR="${INPUT_ROOT}/tf_think_${DATASET}_yesno_only"
RESULT_DIR="${RESULT_ROOT}/${SAVE_NAME}"

python src/run_eval_think.py \
  --model_name      "$MODEL_NAME" \
  --api_key         "$API_KEY" \
  --api_base        "$API_BASE" \
  --input_dir       "$INPUT_DIR" \
  --result_dir      "$RESULT_DIR" \
  --max_new_tokens_init 8192 \
  --think_mode      true \
  --reasoning_model true \
  --temperature     0.0 \
  --debug           false \
  > "${LOG_DIR}/${DATASET}_${SAVE_NAME}_thinkinput.log" 2>&1
