#!/usr/bin/env bash
# ============================================================
# start_vllm_server.sh
#
# Launches an OpenAI-compatible vLLM server that exposes the trained
# pointwise reranker. All evaluation scripts (run_eval_*.sh) talk to
# this server via the OpenAI-compatible HTTP endpoint.
#
# Usage:
#   MODEL_PATH=/path/to/your/sft_ckpt bash start_vllm_server.sh
#
# After the server is up, run one of the run_eval_*.sh scripts in
# another shell.
# ============================================================
set -euo pipefail

PORT=${PORT:-8118}
SERVED_NAME=${SERVED_NAME:-rele_pointwise}
MODEL_PATH=${MODEL_PATH:?"set MODEL_PATH=/path/to/sft_ckpt"}
TP_SIZE=${TP_SIZE:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export NCCL_SOCKET_IFNAME=^lo,docker0

CUDA_VISIBLE_DEVICES=${GPUS} python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --max-model-len "$MAX_MODEL_LEN" \
    --task auto \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE"
