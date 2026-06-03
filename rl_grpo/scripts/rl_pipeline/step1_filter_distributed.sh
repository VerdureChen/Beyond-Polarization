#!/usr/bin/env bash
# ============================================================
# step1_filter_distributed.sh - 多机分布式过滤 (在Head节点运行)
#
# 用法: bash step1_filter_distributed.sh [SHARD_TOTAL]
#   默认 SHARD_TOTAL = 集群节点数 (NUM_NODES)
#   每台机器跑一个 shard, 完成后自动合并
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/config.sh"

SHARD_TOTAL=${1:-$NUM_NODES}
ALL_IPS=("$HEAD_NODE_IP" "${WORKER_IPS[@]}")

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Step1 分布式过滤: $SHARD_TOTAL 个 shard on ${#ALL_IPS[@]} 台机器"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

LOG_FILE="${LOG_DIR}/step1_distributed.log"
exec > >(tee -a "$LOG_FILE") 2>&1

# ==================== 预检: 连通性 & 环境 ====================
echo "[Pre-check] 检测各节点连通性和环境..."
echo ""
PRE_FAILED=0

for i in $(seq 0 $((SHARD_TOTAL - 1))); do
    IP="${ALL_IPS[$i]}"

    if [ "$IP" == "$HEAD_NODE_IP" ]; then
        # 本机检查
        if command -v conda &>/dev/null && conda env list 2>/dev/null | grep -q "verl"; then
            echo "  ✓ [$IP] (本机) conda verl 环境正常"
        else
            echo "  ✗ [$IP] (本机) conda verl 环境不存在!"
            PRE_FAILED=$((PRE_FAILED + 1))
        fi
    else
        # 远程检查: SSH连通 + conda verl + GPU可见 + 脚本路径存在
        CHECK_RESULT=$(ssh -o ConnectTimeout=10 -o BatchMode=yes "$IP" bash -lc "
            echo 'SSH_OK'
            source ${CONDA_PREFIX}/etc/profile.d/conda.sh
            if conda activate verl 2>/dev/null; then
                echo 'CONDA_OK'
            else
                echo 'CONDA_FAIL'
            fi
            if [ -f $SCRIPT_DIR/step1_filter.sh ]; then
                echo 'SCRIPT_OK'
            else
                echo 'SCRIPT_FAIL'
            fi
            python3 -c 'import torch; print(f\"GPU_COUNT={torch.cuda.device_count()}\")' 2>/dev/null || echo 'GPU_FAIL'
        " 2>&1) || CHECK_RESULT="SSH_FAIL"

        # 解析结果
        if echo "$CHECK_RESULT" | grep -q "SSH_FAIL"; then
            echo "  ✗ [$IP] SSH 连接失败!"
            PRE_FAILED=$((PRE_FAILED + 1))
        elif echo "$CHECK_RESULT" | grep -q "CONDA_FAIL"; then
            echo "  ✗ [$IP] SSH通, 但 conda verl 环境激活失败!"
            PRE_FAILED=$((PRE_FAILED + 1))
        elif echo "$CHECK_RESULT" | grep -q "SCRIPT_FAIL"; then
            echo "  ✗ [$IP] SSH通, 环境通, 但脚本路径不存在: $SCRIPT_DIR/step1_filter.sh"
            PRE_FAILED=$((PRE_FAILED + 1))
        elif echo "$CHECK_RESULT" | grep -q "GPU_FAIL"; then
            echo "  ✗ [$IP] SSH通, 环境通, 但 GPU 不可用!"
            PRE_FAILED=$((PRE_FAILED + 1))
        else
            GPU_INFO=$(echo "$CHECK_RESULT" | grep "GPU_COUNT" || echo "GPU_COUNT=?")
            echo "  ✓ [$IP] SSH通, conda verl通, 脚本存在, $GPU_INFO"
        fi
    fi
done

echo ""
if [ $PRE_FAILED -gt 0 ]; then
    echo "[Pre-check] ✗ $PRE_FAILED 个节点检查失败, 中止!"
    exit 1
fi
echo "[Pre-check] ✓ 所有 $SHARD_TOTAL 个节点就绪"
echo ""

# 启动各 shard
PIDS=()
for i in $(seq 0 $((SHARD_TOTAL - 1))); do
    IP="${ALL_IPS[$i]}"
    echo "[$(date '+%H:%M:%S')] Starting shard $i/$SHARD_TOTAL on $IP..."

    if [ "$IP" == "$HEAD_NODE_IP" ]; then
        # 本机直接运行
        bash "$SCRIPT_DIR/step1_filter.sh" --shard "$i/$SHARD_TOTAL" &
        PIDS+=($!)
    else
        # SSH 到远程机器
        ssh "$IP" bash -lc "
            cd $SCRIPT_DIR
            source ${CONDA_PREFIX}/etc/profile.d/conda.sh
            conda activate verl
            bash step1_filter.sh --shard $i/$SHARD_TOTAL
        " &
        PIDS+=($!)
    fi
done

echo ""
echo "[$(date '+%H:%M:%S')] All $SHARD_TOTAL shards launched. Waiting..."
echo ""

# 等待所有完成
FAILED=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "[$(date '+%H:%M:%S')] Shard $i completed successfully."
    else
        echo "[$(date '+%H:%M:%S')] [ERROR] Shard $i failed!"
        FAILED=$((FAILED + 1))
    fi
done

if [ $FAILED -gt 0 ]; then
    echo "[ERROR] $FAILED shards failed. Fix errors and re-run failed shards."
    exit 1
fi

# 自动合并
echo ""
echo "[$(date '+%H:%M:%S')] All shards done. Merging..."
bash "$SCRIPT_DIR/step1_filter.sh" --merge "$SHARD_TOTAL"

echo ""
echo "[$(date '+%H:%M:%S')] Step1 distributed complete!"
