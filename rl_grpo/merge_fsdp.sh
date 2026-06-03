python -m verl.model_merger merge   --backend fsdp   \
    --local_dir ${GRPO_CKPT_DIR}/qwen3-0.6B_diversity_v4_div/global_step_244/actor \
    --target_dir ${GRPO_CKPT_DIR}/qwen3-0.6B_diversity_v4_div/global_step_244/actor/huggingface