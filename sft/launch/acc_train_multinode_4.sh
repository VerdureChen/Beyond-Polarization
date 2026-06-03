#!/bin/bash

# 确保在遇到错误时脚本会退出
set -e

# --- 检查 RANK 参数 ---
if [ -z "$1" ]; then
    echo "错误: 请提供机器的 RANK (例如: ./run_multi_node.sh 0)"
    exit 1
fi
MACHINE_RANK=$1
export NCCL_IB_DISABLE=0   
export NCCL_SOCKET_IFNAME=bond1
export GLOO_SOCKET_IFNAME=bond1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET
export NCCL_IB_GDR_LEVEL=0
export NCCL_IB_HCA="=mlx5_bond_1,=mlx5_bond_2,=mlx5_bond_3,=mlx5_bond_4,=mlx5_bond_5,=mlx5_bond_6,=mlx5_bond_7,=mlx5_bond_8"
export NCCL_IB_MERGE_NICS=1
export NCCL_NET_GDR_LEVEL=0
export NCCL_IB_PCI_RELAXED_ORDERING=0
export NCCL_CUMEM_ENABLE=0
export NCCL_IBEXT_DISABLE=1
# export NCCL_IB_DISABLE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="localhost,127.0.0.1,::1"
export MASTER_ADDR="<MASTER_NODE_IP>" #"<ALT_NODE_IP>" # <--- !!! 修改为主节点的 IP 地址 !!!
export MASTER_PORT="12677"         # <--- 确保这个端口在所有节点上都可用
echo "=============================================="
echo "DEBUG INFO ON NODE: $(hostname)"
echo "MASTER_ADDR is: $MASTER_ADDR"
echo "MASTER_PORT is: $MASTER_PORT"
echo "NCCL_SOCKET_IFNAME is: $NCCL_SOCKET_IFNAME"
echo "GLOO_SOCKET_IFNAME is: $GLOO_SOCKET_IFNAME"
echo "NCCL_IB_HCA is: $NCCL_IB_HCA"
echo "=============================================="

RENDERED=$(bash "$(dirname "$0")/_render_yaml.sh" "${PROJECT_ROOT}/examples/train_full/think_input/qwen3_full_sft_32B_new_thinkinput.yaml")
mkdir -p logs/thinkinput_32B
accelerate launch \
--config_file examples/accelerate/multi_node_deepspeed_zero3_rank0_4.yaml \
    --machine_rank $MACHINE_RANK \
    --main_process_ip $MASTER_ADDR \
    --main_process_port $MASTER_PORT \
src/train.py "$RENDERED" > logs/thinkinput_32B/full_rank${MACHINE_RANK}_sft_32B_new_thinkinput.log 2>&1
