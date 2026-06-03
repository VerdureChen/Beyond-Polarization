#!/usr/bin/env bash
# ============================================================
# step6_eval.sh - Phase 6: 评估合并后的模型
#
# 用法:
#   bash step6_eval.sh                      # 评估 latest ckpt
#   bash step6_eval.sh global_step_120      # 评估指定 step
#   bash step6_eval.sh all                  # 评估所有 ckpt
#
# 依赖: ${EVAL_DIR}/scripts/run_eval_think.sh  # adapt to the eval helper
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/config.sh"

LOG_FILE="${LOG_DIR}/step6_eval.log"
EVAL_SCRIPT="${EVAL_DIR}/scripts/run_eval_think.sh  # adapt to the eval helper"

# 评估参数
EVAL_TYPE="cot"         # cot (think模型)
EVAL_PORT_1=8200
EVAL_PORT_2=8201
EVAL_TP=${EVAL_TP:-8}   # 32B 默认 TP=8; 8B 可以用 TP=4
EVAL_GPUS_1="0,1,2,3,4,5,6,7"  # 单模型用全部8卡

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Step 6] 评估模型 (DL + BRIGHT)"
echo "  Ckpt dir: $CKPT_DIR"
echo "  Eval type: $EVAL_TYPE"
echo "  TP: $EVAL_TP"
echo "  Log: $LOG_FILE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

exec > >(tee -a "$LOG_FILE") 2>&1

if [ ! -f "$EVAL_SCRIPT" ]; then
    echo "[ERROR] eval_one_model.sh not found: $EVAL_SCRIPT"
    exit 1
fi

TARGET=${1:-"latest"}

# 收集要评估的 step
STEPS_TO_EVAL=()

if [ "$TARGET" == "all" ]; then
    for step_dir in "$CKPT_DIR"/global_step_*/actor/huggingface; do
        [ -d "$step_dir" ] && STEPS_TO_EVAL+=("$(echo $step_dir | grep -oP 'global_step_\d+')")
    done
elif [ "$TARGET" == "latest" ]; then
    if [ -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
        LATEST_STEP=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
        STEPS_TO_EVAL+=("global_step_${LATEST_STEP}")
    else
        LATEST=$(ls -d "$CKPT_DIR"/global_step_*/actor/huggingface 2>/dev/null | sort -t_ -k3 -n | tail -1)
        if [ -n "$LATEST" ]; then
            STEPS_TO_EVAL+=("$(echo $LATEST | grep -oP 'global_step_\d+')")
        fi
    fi
else
    STEPS_TO_EVAL+=("$TARGET")
fi

if [ ${#STEPS_TO_EVAL[@]} -eq 0 ]; then
    echo "[ERROR] No merged checkpoints found. Run step5_merge.sh first."
    exit 1
fi

echo "[Step6] Will evaluate ${#STEPS_TO_EVAL[@]} checkpoint(s): ${STEPS_TO_EVAL[*]}"
echo ""

PHASE_START=$(date +%s)

cd ${SFT_PROJECT_ROOT}

for STEP in "${STEPS_TO_EVAL[@]}"; do
    HF_MODEL="$CKPT_DIR/$STEP/actor/huggingface"
    SAVE_NAME="${MODEL_SHORT}_${STEP}"

    if [ ! -d "$HF_MODEL" ]; then
        echo "[WARN] HF model not found: $HF_MODEL, skipping."
        continue
    fi

    echo "[$(date '+%H:%M:%S')] ══════════════════════════════════════"
    echo "[$(date '+%H:%M:%S')] Evaluating: $SAVE_NAME"
    echo "[$(date '+%H:%M:%S')] Model: $HF_MODEL"
    echo "[$(date '+%H:%M:%S')] ══════════════════════════════════════"

    bash "$EVAL_SCRIPT" \
        "$HF_MODEL" \
        "$SAVE_NAME" \
        "$EVAL_TYPE" \
        "$EVAL_PORT_1" \
        "$EVAL_TP" \
        "$EVAL_GPUS_1"

    echo "[$(date '+%H:%M:%S')] Done: $SAVE_NAME"
    echo ""
done

PHASE_END=$(date +%s)
echo "[Step6] Total eval duration: $(( (PHASE_END - PHASE_START) / 60 )) min"
echo "[Step6] Results in: ${EVAL_RESULTS_DIR}/"
