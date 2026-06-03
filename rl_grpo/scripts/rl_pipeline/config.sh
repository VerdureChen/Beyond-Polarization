#!/usr/bin/env bash
# ============================================================
# config.sh - shared configuration for the GRPO RL pipeline.
#
# This file is sourced by every step{1..6}_*.sh helper. It mirrors
# the Stage II GRPO setup described in §4 "Reinforcement Learning
# Alignment" of the paper:
#
#   * binary reward (Answer: true|false) with the format gating
#     described in the paper:
#         R = 1[valid] * (alpha*1[think] + beta*1[fmt] + gamma*1[match])
#         alpha=0.1, beta=0.1, gamma=0.8
#     implemented in ../../rewards/think_answer_reward.py
#   * starts from one of the SFT-CoT checkpoints
#         ${SFT_CKPT_DIR}/qwen3-<size>/full/sft-new-think
#   * input parquet shipped under ../../data/:
#         rl_6w_sft0.6B_{train,val}.parquet           (paper +GRPO 0.6B)
#         rl_3w_sft{8B,14B,32B}_{train,val}.parquet   (paper +GRPO 8B/14B/32B)
# ============================================================

# --- which size to train (override at the call site, e.g. SIZE=14B bash run_all.sh) ---
export SIZE="${SIZE:-32B}"
export SIZE_LOWER="$(echo $SIZE | tr 'A-Z' 'a-z')"

# Per-size dataset prefix for the parquet step. The pipeline ships
# precomputed parquet files for each size (see PARQUET_PREFIX below);
# step1+step2 also recompute them from the raw SFT json.
case "$SIZE" in
  0.6B)         export DATASET_TAG="rl_6w_sft0.6B" ;;
  8B|14B|32B)   export DATASET_TAG="rl_3w_sft${SIZE}" ;;
  *)            echo "[config] unsupported SIZE=$SIZE (expected one of 0.6B/8B/14B/32B)"; exit 1 ;;
esac

# --- 模型 / model checkpoint to start RL from ---
export MODEL_PATH="${SFT_CKPT_DIR}/qwen3-${SIZE_LOWER}/full/sft-new-think"
export MODEL_SHORT="qwen3-${SIZE}-grpo-binary"

# --- 数据 / where the raw SFT json lives (only needed for step1 filter) ---
export RAW_DATA_PATH="${SFT_DATA_DIR}/new_train_think.json"
export FILTER_OUTPUT_DIR="${PROJECT_ROOT}/scripts/filter/output"
export PARQUET_OUTPUT_DIR="${PROJECT_ROOT}/data"
export FILTER_OUTPUT="${FILTER_OUTPUT_DIR}/${MODEL_SHORT}_filtered.json"
export CORRECT_SAMPLES="${FILTER_OUTPUT_DIR}/${MODEL_SHORT}_correct_samples.json"

# --- 过滤参数 (paper: 8 samples; keep examples solved 2-6 of 8 times) ---
export N_SAMPLES=8
export MIN_CORRECT=2
export MAX_CORRECT=6
export FILTER_GPUS="0,1,2,3,4,5,6,7"
export FILTER_MAX_MODEL_LEN=4096
export FILTER_GPU_MEM_UTIL=0.95
# 32B requires TP=8 for the filter inference; smaller sizes use TP=1
case "$SIZE" in
  32B) export FILTER_TP=8 ;;
  *)   export FILTER_TP=1 ;;
esac
export FILTER_FORMAT="binary"

# --- 集群 / cluster topology (override on your machine) ---
case "$SIZE" in
  0.6B|8B)     export NUM_NODES="${NUM_NODES:-1}"  ;;
  14B)         export NUM_NODES="${NUM_NODES:-2}"  ;;
  32B)         export NUM_NODES="${NUM_NODES:-8}"  ;;
esac
export GPUS_PER_NODE=8
export HEAD_PORT=6379
export HEAD_NODE_IP="${HEAD_NODE_IP:-<HEAD_NODE_IP>}"
# fill in <WORKER_IP_*> for each worker (length should be NUM_NODES-1)
export WORKER_IPS=("<WORKER_IP_1>" "<WORKER_IP_2>" "<WORKER_IP_3>" "<WORKER_IP_4>" "<WORKER_IP_5>" "<WORKER_IP_6>" "<WORKER_IP_7>")
export NETWORK_INTERFACE="${NETWORK_INTERFACE:-bond1}"

# --- 训练参数 / GRPO hyper-parameters (paper §4 + appendix Implementation Details) ---
export TRAIN_BATCH_SIZE=256
export PPO_MINI_BATCH_SIZE=256
case "$SIZE" in
  32B) export PPO_MICRO_BATCH_SIZE=1; export LOG_PROB_MICRO_BATCH=1; export ROLLOUT_TP=2 ;;
  14B) export PPO_MICRO_BATCH_SIZE=1; export LOG_PROB_MICRO_BATCH=2; export ROLLOUT_TP=1 ;;
  *)   export PPO_MICRO_BATCH_SIZE=2; export LOG_PROB_MICRO_BATCH=4; export ROLLOUT_TP=1 ;;
esac
export ROLLOUT_N=10
export GPU_MEM_UTIL=0.6
export MAX_PROMPT_LEN=2048
export MAX_RESPONSE_LEN=4096
export LR=1e-6
export KL_COEF=0.001
export TOTAL_EPOCHS=2
export SAVE_FREQ=120
export TEST_FREQ=120

export REWARD_FN="${PROJECT_ROOT}/rewards/think_answer_reward.py"
export CKPT_DIR="${GRPO_CKPT_DIR}/${MODEL_SHORT}"
export ROLLOUT_DIR="${GRPO_ROLLOUT_DIR}/${MODEL_SHORT}"
export PROJECT_NAME="GRPO-Qwen3"
export EXPERIMENT_NAME="GRPO-${MODEL_SHORT}"

# --- Parquet ---
export PARQUET_PREFIX="${PARQUET_OUTPUT_DIR}/${DATASET_TAG}"

# --- 日志 ---
export LOG_DIR="${PROJECT_ROOT}/scripts/rl_pipeline/logs/${MODEL_SHORT}"
mkdir -p "$LOG_DIR"
