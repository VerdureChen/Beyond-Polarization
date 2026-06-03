#!/usr/bin/env bash
# ============================================================
# run_eval_multi.sh — Mtag (Fine-Grained Supervision)
#
# Used for: §4 Fine-Grained Supervision. Both Mtag-noCoT and Mtag-CoT
# ckpts emit `<score>0-4</score><answer>true/false</answer>` after
# the (optional) <think>...</think> block. This script parses BOTH
# the score-token logits (0..4) and the answer-token logits
# (true/false) at the corresponding positions; the final relevance
# is a weighted combination of the two heads (see run_eval_multi.py).
#
# Pass --think_mode=true for Mtag-CoT and --think_mode=false for
# Mtag-noCoT (i.e. no rationale, but the same dual-token output
# format).
#
# Prerequisite:
#   - vLLM server running at $API_BASE serving the Mtag ckpt
#   - $INPUT_ROOT contains multi_{DL,BRIGHT}_yesno-score
#
# Usage:
#   THINK_MODE=true bash run_eval_multi.sh <save_name> <DL|BRIGHT>
# ============================================================
set -euo pipefail

SAVE_NAME=${1:?"argv1: save_name"}
DATASET=${2:?"argv2: DL or BRIGHT"}

PORT=${PORT:-8118}
API_BASE=${API_BASE:-http://localhost:${PORT}/v1}
API_KEY=${API_KEY:-any-string}
MODEL_NAME=${MODEL_NAME:?"set MODEL_NAME=/path/to/mtag_ckpt"}
THINK_MODE=${THINK_MODE:-true}    # true: Mtag-CoT, false: Mtag-noCoT
REASONING_MODEL=${REASONING_MODEL:-false}

INPUT_ROOT=${INPUT_ROOT:-./input}
RESULT_ROOT=${RESULT_ROOT:-./main_result_multi}
LOG_DIR=${LOG_DIR:-./logs}
mkdir -p "$LOG_DIR" "$RESULT_ROOT"

INPUT_DIR="${INPUT_ROOT}/multi_${DATASET}_yesno-score"
RESULT_DIR="${RESULT_ROOT}/${SAVE_NAME}"

python src/run_eval_multi.py \
  --model_name      "$MODEL_NAME" \
  --api_key         "$API_KEY" \
  --api_base        "$API_BASE" \
  --input_dir       "$INPUT_DIR" \
  --result_dir      "$RESULT_DIR" \
  --max_new_tokens_init 8192 \
  --think_mode      "$THINK_MODE" \
  --reasoning_model "$REASONING_MODEL" \
  --temperature     0.0 \
  --debug           false \
  > "${LOG_DIR}/${DATASET}_${SAVE_NAME}_multi.log" 2>&1
