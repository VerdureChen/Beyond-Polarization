#!/usr/bin/env bash
# ============================================================
# run_all.sh - 串联所有步骤 (可选)
#
# 用法:
#   全量: bash run_all.sh
#   从某步开始: bash run_all.sh --from 3   (从step3开始)
#   分布式过滤: bash run_all.sh --distributed
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

FROM_STEP=1
DISTRIBUTED=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --from) FROM_STEP=$2; shift 2 ;;
        --distributed) DISTRIBUTED=true; shift ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  RL Pipeline - Full Run (from step $FROM_STEP)              ║"
echo "║  $(date)"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

if [ $FROM_STEP -le 1 ]; then
    if [ "$DISTRIBUTED" = true ]; then
        echo ">>> Step 1: Distributed Filter"
        bash "$SCRIPT_DIR/step1_filter_distributed.sh"
    else
        echo ">>> Step 1: Single-machine Filter"
        bash "$SCRIPT_DIR/step1_filter.sh"
    fi
    echo ""
fi

if [ $FROM_STEP -le 2 ]; then
    echo ">>> Step 2: To Parquet"
    bash "$SCRIPT_DIR/step2_to_parquet.sh"
    echo ""
fi

if [ $FROM_STEP -le 3 ]; then
    echo ">>> Step 3: Start Cluster"
    bash "$SCRIPT_DIR/step3_start_cluster.sh"
    echo ""
fi

if [ $FROM_STEP -le 4 ]; then
    echo ">>> Step 4: Train"
    bash "$SCRIPT_DIR/step4_train.sh"
    echo ""
fi

if [ $FROM_STEP -le 5 ]; then
    echo ">>> Step 5: Merge FSDP → HuggingFace"
    bash "$SCRIPT_DIR/step5_merge.sh"
    echo ""
fi

if [ $FROM_STEP -le 6 ]; then
    echo ">>> Step 6: Evaluate"
    bash "$SCRIPT_DIR/step6_eval.sh"
    echo ""
fi

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  ALL DONE: $(date)"
echo "╚══════════════════════════════════════════════════════════╝"
