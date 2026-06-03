#!/usr/bin/env bash
# ============================================================
# step4_train.sh - Phase 4: 提交 GRPO 训练任务
#
# 用法: bash step4_train.sh
#   前置条件: step3 已启动集群
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/config.sh"

LOG_FILE="${LOG_DIR}/step4_train.log"

# 检查 parquet 文件
TRAIN_PARQUET="${PARQUET_PREFIX}_train.parquet"
VAL_PARQUET="${PARQUET_PREFIX}_val.parquet"

if [ ! -f "$TRAIN_PARQUET" ]; then
    echo "[ERROR] Train parquet not found: $TRAIN_PARQUET"
    echo "  Run step2_to_parquet.sh first."
    exit 1
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Step 4] 提交 GRPO 训练"
echo "  Model: $MODEL_PATH"
echo "  Data: $TRAIN_PARQUET"
echo "  Epochs: $TOTAL_EPOCHS, Batch: $TRAIN_BATCH_SIZE"
echo "  Ckpt: $CKPT_DIR"
echo "  Log: $LOG_FILE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

exec > >(tee -a "$LOG_FILE") 2>&1

# 检查集群状态
echo "[Step4] Checking cluster..."
python3 -c "
import ray
ray.init(address='auto')
nodes = [n for n in ray.nodes() if n['Alive']]
gpus = sum(n['Resources'].get('GPU', 0) for n in nodes)
print(f'  Cluster: {len(nodes)} nodes, {int(gpus)} GPUs')
if len(nodes) < $NUM_NODES:
    print(f'  [ERROR] Need $NUM_NODES nodes, got {len(nodes)}. Run step3 first.')
    exit(1)
ray.shutdown()
"

echo "[Step4] Submitting ray job..."
echo ""

export NETWORK_INTERFACE

ray job submit --address="http://$HEAD_NODE_IP:8265" \
 --runtime-env-json='{
    "env_vars": {
      "NCCL_SOCKET_IFNAME": "'"$NETWORK_INTERFACE"'",
      "GLOO_SOCKET_IFNAME": "'"$NETWORK_INTERFACE"'",
      "TP_SOCKET_IFNAME": "'"$NETWORK_INTERFACE"'",
      "NCCL_DEBUG": "INFO",
      "TORCH_DISTRIBUTED_DEFAULT_TIMEOUT": "3600",
      "NCCL_TIMEOUT": "3600"
    }
  }' \
 -- \
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files=$TRAIN_PARQUET \
  data.val_files=$VAL_PARQUET \
  data.prompt_key=prompt \
  data.max_prompt_length=$MAX_PROMPT_LEN \
  data.max_response_length=$MAX_RESPONSE_LEN \
  data.train_batch_size=$TRAIN_BATCH_SIZE \
  data.filter_overlong_prompts=true \
  data.filter_overlong_prompts_workers=32 \
  data.truncation=error \
  custom_reward_function.path=$REWARD_FN \
  custom_reward_function.name=compute_score \
  actor_rollout_ref.hybrid_engine=true \
  actor_rollout_ref.model.path=$MODEL_PATH \
  actor_rollout_ref.model.trust_remote_code=true \
  actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.response_length=$MAX_RESPONSE_LEN \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM_UTIL \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH \
  actor_rollout_ref.rollout.n=$ROLLOUT_N \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.do_sample=true \
  actor_rollout_ref.rollout.enforce_eager=false \
  actor_rollout_ref.rollout.free_cache_engine=false \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=$KL_COEF \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.optim.lr=$LR \
  actor_rollout_ref.actor.fsdp_config.param_offload=false \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH \
  actor_rollout_ref.ref.fsdp_config.param_offload=false \
  actor_rollout_ref.ref.fsdp_config.optimizer_offload=false \
  trainer.nnodes=$NUM_NODES \
  trainer.n_gpus_per_node=$GPUS_PER_NODE \
  trainer.rollout_data_dir=$ROLLOUT_DIR \
  trainer.total_epochs=$TOTAL_EPOCHS \
  trainer.save_freq=$SAVE_FREQ \
  trainer.test_freq=$TEST_FREQ \
  trainer.default_local_dir=$CKPT_DIR \
  trainer.project_name="$PROJECT_NAME" \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.logger='["console","tensorboard"]'

echo ""
echo "[Step4] Training complete."
echo "  Ckpt: $CKPT_DIR"
