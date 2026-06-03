#!/usr/bin/env bash
# ============================================================
# step3_start_cluster.sh - Phase 3: 启动 Ray 集群
#
# 用法: bash step3_start_cluster.sh
#   自动 SSH 启动 Head + Workers, 等待所有节点就绪
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/config.sh"

LOG_FILE="${LOG_DIR}/step3_cluster.log"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Step 3] 启动 Ray 集群"
echo "  Head: $HEAD_NODE_IP"
echo "  Workers: ${WORKER_IPS[*]}"
echo "  Nodes: $NUM_NODES, GPUs/node: $GPUS_PER_NODE"
echo "  Log: $LOG_FILE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

exec > >(tee -a "$LOG_FILE") 2>&1

# 环境变量
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY="127.0.0.1,localhost,${HEAD_NODE_IP},10.0.0.0/8,192.168.0.0/16,172.16.0.0/12"
export no_proxy="$NO_PROXY"
export RAY_ENABLE_DASHBOARD=0
export HYDRA_FULL_ERROR=1
export RAY_NODE_IP_ADDRESS="$HEAD_NODE_IP"
export NETWORK_INTERFACE

# Conda
CONDA_BIN_PATH="$(command -v conda || true)"
if [ -z "${CONDA_BIN_PATH}" ]; then
  for path in "$HOME/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda"; do
    [ -f "$path" ] && CONDA_BIN_PATH="$path" && break
  done
fi
if [ -z "${CONDA_BIN_PATH:-}" ]; then
  echo "[ERROR] Cannot find conda"
  exit 1
fi
CONDA_ROOT="$(dirname "$(dirname "$CONDA_BIN_PATH")")"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate rl-env
echo "[Step3] Conda env: rl-env"

unset RAY_AUTH_MODE RAY_AUTH_TOKEN RAY_AUTH_TOKEN_PATH RAY_JOB_HEADERS

# 启动 Head
echo "[$(date '+%H:%M:%S')] Stopping existing Ray..."
ray stop -f || true
sleep 2

echo "[$(date '+%H:%M:%S')] Starting Ray Head..."
ray start --head \
    --node-ip-address="$HEAD_NODE_IP" \
    --port=$HEAD_PORT \
    --num-gpus=$GPUS_PER_NODE \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265 \
    --dashboard-agent-grpc-port=5233

echo "[$(date '+%H:%M:%S')] Head started."

# SSH 启动 Workers
echo "[$(date '+%H:%M:%S')] Starting ${#WORKER_IPS[@]} workers..."
for WORKER_IP in "${WORKER_IPS[@]}"; do
    echo "  -> $WORKER_IP"
    ssh "$WORKER_IP" bash -lc "
        export NO_PROXY='127.0.0.1,localhost,${HEAD_NODE_IP},10.0.0.0/8,192.168.0.0/16,172.16.0.0/12'
        export no_proxy=\$NO_PROXY
        export TORCH_DISTRIBUTED_DEFAULT_TIMEOUT=7200
        export NCCL_TIMEOUT=7200
        source ${CONDA_PREFIX}/etc/profile.d/conda.sh
        conda activate rl-env
        ray stop -f 2>/dev/null || true
        sleep 1
        ray start --address=${HEAD_NODE_IP}:${HEAD_PORT} --num-gpus=${GPUS_PER_NODE}
    " &
done
wait
echo "[$(date '+%H:%M:%S')] Worker start commands sent."

# 等待集群就绪
echo "[$(date '+%H:%M:%S')] Waiting for $NUM_NODES nodes..."
python3 -c "
import ray, time, sys
ray.init(address='auto')
target = $NUM_NODES
timeout = 600  # seconds
start = time.time()
while True:
    alive = [n for n in ray.nodes() if n['Alive']]
    print(f'  Nodes: {len(alive)}/{target}', flush=True)
    if len(alive) >= target:
        print('  All nodes ready!')
        break
    if time.time() - start > timeout:
        print(f'  [ERROR] Timeout ({timeout}s): only {len(alive)}/{target} nodes')
        sys.exit(1)
    time.sleep(5)
ray.shutdown()
"

echo ""
echo "[Step3] Cluster ready! ($NUM_NODES nodes × $GPUS_PER_NODE GPUs = $((NUM_NODES * GPUS_PER_NODE)) total GPUs)"
