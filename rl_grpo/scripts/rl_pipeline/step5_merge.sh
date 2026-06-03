#!/usr/bin/env bash
# ============================================================
# step5_merge.sh - Phase 5: 合并 FSDP ckpt 为 HuggingFace 模型
#
# 用法:
#   bash step5_merge.sh                  # 自动找 latest ckpt 合并
#   bash step5_merge.sh global_step_120  # 指定 step 合并
#   bash step5_merge.sh all              # 合并所有 ckpt
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/config.sh"

LOG_FILE="${LOG_DIR}/step5_merge.log"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Step 5] 合并 FSDP checkpoint → HuggingFace 模型"
echo "  Ckpt dir: $CKPT_DIR"
echo "  Log: $LOG_FILE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

exec > >(tee -a "$LOG_FILE") 2>&1

if [ ! -d "$CKPT_DIR" ]; then
    echo "[ERROR] Ckpt directory not found: $CKPT_DIR"
    exit 1
fi

TARGET=${1:-"latest"}

# 收集要合并的 step 目录
STEPS_TO_MERGE=()

if [ "$TARGET" == "all" ]; then
    # 合并所有 global_step_* 目录
    for step_dir in "$CKPT_DIR"/global_step_*; do
        [ -d "$step_dir" ] && STEPS_TO_MERGE+=("$(basename $step_dir)")
    done
elif [ "$TARGET" == "latest" ]; then
    # 读取 latest_checkpointed_iteration.txt 或找最大 step
    if [ -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
        LATEST_STEP=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
        STEPS_TO_MERGE+=("global_step_${LATEST_STEP}")
    else
        # 找最大的 global_step
        LATEST=$(ls -d "$CKPT_DIR"/global_step_* 2>/dev/null | sort -t_ -k3 -n | tail -1)
        if [ -n "$LATEST" ]; then
            STEPS_TO_MERGE+=("$(basename $LATEST)")
        fi
    fi
else
    # 用户指定的 step
    STEPS_TO_MERGE+=("$TARGET")
fi

if [ ${#STEPS_TO_MERGE[@]} -eq 0 ]; then
    echo "[ERROR] No checkpoints found to merge in $CKPT_DIR"
    exit 1
fi

echo "[Step5] Will merge ${#STEPS_TO_MERGE[@]} checkpoint(s): ${STEPS_TO_MERGE[*]}"
echo ""

PHASE_START=$(date +%s)

for STEP in "${STEPS_TO_MERGE[@]}"; do
    LOCAL_DIR="$CKPT_DIR/$STEP/actor"
    TARGET_DIR="$CKPT_DIR/$STEP/actor/huggingface"

    if [ ! -d "$LOCAL_DIR" ]; then
        echo "[WARN] Actor dir not found: $LOCAL_DIR, skipping."
        continue
    fi

    # if [ -d "$TARGET_DIR" ] && [ "$(ls -A $TARGET_DIR 2>/dev/null)" ]; then
    #     echo "[SKIP] Already merged: $TARGET_DIR"
    #     continue
    # fi

    echo "[$(date '+%H:%M:%S')] Merging $STEP..."
    python -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "$LOCAL_DIR" \
        --target_dir "$TARGET_DIR"

    echo "[$(date '+%H:%M:%S')] Done: $TARGET_DIR"
    echo ""
done

PHASE_END=$(date +%s)
echo "[Step5] Total duration: $(( (PHASE_END - PHASE_START) / 60 )) min"
echo "[Step5] Merged models:"
for STEP in "${STEPS_TO_MERGE[@]}"; do
    echo "  $CKPT_DIR/$STEP/actor/huggingface"
done
