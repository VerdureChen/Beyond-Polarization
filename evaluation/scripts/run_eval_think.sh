#!/usr/bin/env bash
# ============================================================
# run_eval_think.sh — Pointwise CoT
#
# Used for: zero-shot CoT, SFT CoT (DS / Gem), scaling-{10k,100k,200k}-cot,
# +GRPO ckpts, and Decouple stage 1 ("thinkonly") evaluations.
# Reads "tf_think_${dataset}_yesno_only", lets the model emit
# <think>...</think> first, then parses logits at "Answer:".
#
# Prerequisite:
#   - vLLM server running at $API_BASE
#   - $INPUT_ROOT contains tf_think_{DL,BRIGHT}_yesno_only
#
# Usage:
#   bash run_eval_think.sh <save_name> <DL|BRIGHT>
# ============================================================
set -euo pipefail

SAVE_NAME=${1:?"argv1: save_name"}
DATASET=${2:?"argv2: DL or BRIGHT"}

PORT=${PORT:-8118}
API_BASE=${API_BASE:-http://localhost:${PORT}/v1}
API_KEY=${API_KEY:-any-string}
MODEL_NAME=${MODEL_NAME:?"set MODEL_NAME=/path/to/sft_ckpt"}

INPUT_ROOT=${INPUT_ROOT:-./input}
RESULT_ROOT=${RESULT_ROOT:-./main_result}
LOG_DIR=${LOG_DIR:-./logs}
mkdir -p "$LOG_DIR" "$RESULT_ROOT"

INPUT_DIR="${INPUT_ROOT}/tf_think_${DATASET}_yesno_only"
RESULT_DIR="${RESULT_ROOT}/${SAVE_NAME}"

python src/run_eval.py \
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
  > "${LOG_DIR}/${DATASET}_${SAVE_NAME}_think.log" 2>&1
