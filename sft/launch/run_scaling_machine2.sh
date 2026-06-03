#!/bin/bash
# Machine 2: qwen2.5-14B scaling experiments (6 tasks)
set -e
cd ${PROJECT_ROOT}
mkdir -p log_scaling

run_one () {
  local YAML="$1" LOG="$2" TAG="$3"
  echo "=== ${TAG} ==="
  local RENDERED
  RENDERED=$(bash "$(dirname "$0")/_render_yaml.sh" "${PROJECT_ROOT}/${YAML}")
  accelerate launch \
    --config_file examples/accelerate/deepspeed_zero2.yaml \
    src/train.py "$RENDERED" > "${LOG}" 2>&1
}

run_one examples/train_multi/scaling/qwen2.5_14B_10k_cot.yaml    log_scaling/qwen2.5_14b_10k_cot.log    "[1/6] qwen2.5-14B 10k cot"
run_one examples/train_multi/scaling/qwen2.5_14B_10k_nocot.yaml  log_scaling/qwen2.5_14b_10k_nocot.log  "[2/6] qwen2.5-14B 10k nocot"
run_one examples/train_multi/scaling/qwen2.5_14B_100k_cot.yaml   log_scaling/qwen2.5_14b_100k_cot.log   "[3/6] qwen2.5-14B 100k cot"
run_one examples/train_multi/scaling/qwen2.5_14B_100k_nocot.yaml log_scaling/qwen2.5_14b_100k_nocot.log "[4/6] qwen2.5-14B 100k nocot"
run_one examples/train_multi/scaling/qwen2.5_14B_200k_cot.yaml   log_scaling/qwen2.5_14b_200k_cot.log   "[5/6] qwen2.5-14B 200k cot"
run_one examples/train_multi/scaling/qwen2.5_14B_200k_nocot.yaml log_scaling/qwen2.5_14b_200k_nocot.log "[6/6] qwen2.5-14B 200k nocot"

echo "=== Machine 2 ALL DONE ==="
