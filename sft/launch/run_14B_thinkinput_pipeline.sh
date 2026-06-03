#!/bin/bash
# ============================================================
# run_14B_thinkinput_pipeline.sh
# 完整流程:
#   Stage 1: 训练 thinkonly (学会思考)
#   Stage 2: 训练 thinkinput (学会直接给答案)
#   Stage 3: 用 thinkonly 对测试数据生成 think
#   Stage 4: 用 thinkinput 对带 think 的测试数据预测 Answer
# ============================================================
cd ${PROJECT_ROOT}
mkdir -p logs/thinkinput_14B

MODEL_THINKONLY="${CKPT_DIR}/qwen3-14b/full/sft-thinkonly"
MODEL_THINKINPUT="${CKPT_DIR}/qwen3-14b/full/sft-thinkinput"
EVAL_BASE="${EVAL_DIR}"
INPUT_WITH_THINK_DIR="${EVAL_BASE}/input_with_think_14B"

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Qwen3-14B ThinkInput Pipeline                         ║"
echo "║  Start: $(date)"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# ==================== Stage 1: ThinkOnly ====================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Stage 1/4] Training ThinkOnly (学会思考)"
echo "  Base: Qwen3-14B → Output: sft-thinkonly"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# RENDERED=$(bash "$(dirname "$0")/_render_yaml.sh" "${PROJECT_ROOT}/examples/train_full/think_input/qwen3_full_sft_14B_new_thinkonly.yaml")
# accelerate launch \
# --config_file examples/accelerate/deepspeed_zero2.yaml \
# src/train.py "$RENDERED" \
# > logs/thinkinput_14B/stage1_thinkonly.log 2>&1

echo "[Stage 1] Done: $(date)"
echo ""

# ==================== Stage 2: ThinkInput ====================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Stage 2/4] Training ThinkInput (学会直接回答)"
echo "  Base: sft-thinkonly → Output: sft-thinkinput"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# RENDERED=$(bash "$(dirname "$0")/_render_yaml.sh" "${PROJECT_ROOT}/examples/train_full/think_input/qwen3_full_sft_14B_new_thinkinput.yaml")
# accelerate launch \
# --config_file examples/accelerate/deepspeed_zero2.yaml \
# src/train.py "$RENDERED" \
# > logs/thinkinput_14B/stage2_thinkinput.log 2>&1

echo "[Stage 2] Done: $(date)"
echo ""

# ==================== Stage 3: 用 ThinkOnly 生成测试 think ====================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Stage 3/4] 用 ThinkOnly 模型对测试数据生成 think"
echo "  Model: $MODEL_THINKONLY"
echo "  Output: $INPUT_WITH_THINK_DIR"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

source ${CONDA_PREFIX}/etc/profile.d/conda.sh
conda activate eval-env
# 3.1 启动 vLLM (thinkonly)
PORT=8200
TP_SIZE=8
GPUS="0,1,2,3,4,5,6,7"

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export NCCL_SOCKET_IFNAME=^lo,docker0

echo "[Stage 3] Starting vLLM for thinkonly..."
CUDA_VISIBLE_DEVICES=$GPUS python3 -m vllm.entrypoints.openai.api_server \
    --model $MODEL_THINKONLY \
    --served-model-name rele_pointwise \
    --max-model-len 32768 \
    --task auto \
    --port $PORT \
    --tensor-parallel-size $TP_SIZE \
    > logs/thinkinput_14B/vllm_thinkonly.log 2>&1 &
VLLM_PID=$!

# 等待服务就绪
for i in {1..3600}; do
    if curl -s "http://localhost:$PORT/v1/models" > /dev/null 2>&1; then
        echo "[Stage 3] vLLM ready (waited ${i}x2s)"
        break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "[ERROR] vLLM died"; exit 1
    fi
    sleep 2
done

# 3.2 对 DL 和 BRIGHT 生成 think
cd "$EVAL_BASE"
THINKONLY_RESULT_DIR="${EVAL_BASE}/main_result_tf/qwen3-14b-sft-thinkonly"

for DATASET in DL BRIGHT; do
    echo "[Stage 3] Generating think for $DATASET..."
    python src/run_eval_think.py \
      --model_name "$MODEL_THINKONLY" \
      --api_key "any-string" \
      --api_base "http://localhost:$PORT/v1" \
      --input_dir "input/tf_think_${DATASET}_yesno_only" \
      --result_dir "$THINKONLY_RESULT_DIR" \
      --max_new_tokens_init 8192 \
      --think_mode true \
      --reasoning_model true \
      --temperature 0.0 \
      --debug false \
      > logs/${DATASET}_qwen3-14b-sft-thinkonly.log 2>&1
    echo "[Stage 3] $DATASET think generation done."
done

# 3.3 关闭 vLLM
kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null || true
echo "[Stage 3] vLLM stopped."

# 3.4 从 thinkonly 结果构建 input_with_think 测试数据
echo "[Stage 3] Building input_with_think from thinkonly results..."
mkdir -p "$INPUT_WITH_THINK_DIR/tf_think_DL_yesno_only"
mkdir -p "$INPUT_WITH_THINK_DIR/tf_think_BRIGHT_yesno_only"

python3 -c "
import json, os, re
from pathlib import Path

eval_base = '$EVAL_BASE'
thinkonly_result_dir = '$THINKONLY_RESULT_DIR'
output_base = '$INPUT_WITH_THINK_DIR'

for dataset in ['DL', 'BRIGHT']:
    input_dir = f'tf_think_{dataset}_yesno_only'
    result_subdir = os.path.join(thinkonly_result_dir, input_dir, 'sft-thinkonly', 'think')
    output_dir = os.path.join(output_base, input_dir)
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(result_subdir):
        print(f'[WARN] Result dir not found: {result_subdir}')
        continue

    for result_file in Path(result_subdir).glob('*.jsonl'):
        # 从结果文件名推断原始输入文件名
        # e.g., dl19.sft-thinkonly_pointwise_think.jsonl -> dl19.yesno_only.jsonl
        stem = result_file.stem  # dl19.sft-thinkonly_pointwise_think
        base_name = stem.split('.')[0]  # dl19
        output_file = os.path.join(output_dir, f'{base_name}.yesno_only.jsonl')

        items_out = []
        with open(result_file, 'r') as f:
            for line in f:
                item = json.loads(line)
                response = item.get('response', '')
                # 提取 think 内容
                think_match = re.search(r'(<think>.*?</think>)', response, re.DOTALL)
                think_block = think_match.group(1) if think_match else ''
                # 构建新 input: 原始 input + think
                original_input = item.get('input', '')
                new_input = original_input + think_block
                # 保留原始字段，替换 input
                new_item = {
                    'qid': item.get('qid', ''),
                    'query': item.get('query', ''),
                    'docid': item.get('docid', ''),
                    'title': item.get('title', ''),
                    'passage': item.get('passage', ''),
                    'label': item.get('label', ''),
                    'task_type': item.get('task_type', ''),
                    'predict_way': item.get('predict_way', ''),
                    'input': new_input,
                }
                items_out.append(new_item)

        with open(output_file, 'w') as f:
            for item in items_out:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f'  {output_file}: {len(items_out)} items')

print('[Stage 3] input_with_think generation complete!')
"
echo "[Stage 3] Done: $(date)"
echo ""

# ==================== Stage 4: 用 ThinkInput 评估 ====================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  [Stage 4/4] 用 ThinkInput 模型评估 (读取带 think 的输入)"
echo "  Model: $MODEL_THINKINPUT"
echo "  Input: $INPUT_WITH_THINK_DIR"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 4.1 启动 vLLM (thinkinput)
cd ${PROJECT_ROOT}
echo "[Stage 4] Starting vLLM for thinkinput..."
CUDA_VISIBLE_DEVICES=$GPUS python3 -m vllm.entrypoints.openai.api_server \
    --model $MODEL_THINKINPUT \
    --served-model-name rele_pointwise \
    --max-model-len 32768 \
    --task auto \
    --port $PORT \
    --tensor-parallel-size $TP_SIZE \
    > logs/thinkinput_14B/vllm_thinkinput.log 2>&1 &
VLLM_PID=$!

for i in {1..3600}; do
    if curl -s "http://localhost:$PORT/v1/models" > /dev/null 2>&1; then
        echo "[Stage 4] vLLM ready (waited ${i}x2s)"
        break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "[ERROR] vLLM died"; exit 1
    fi
    sleep 2
done

# 4.2 评估
cd "$EVAL_BASE"
THINKINPUT_RESULT_DIR="${EVAL_BASE}/main_result_tf/qwen3-14b-sft-thinkinput"

for DATASET in DL BRIGHT; do
    echo "[Stage 4] Evaluating thinkinput on $DATASET..."
    python src/run_eval_think.py \
      --model_name "$MODEL_THINKINPUT" \
      --api_key "any-string" \
      --api_base "http://localhost:$PORT/v1" \
      --input_dir "${INPUT_WITH_THINK_DIR}/tf_think_${DATASET}_yesno_only" \
      --result_dir "$THINKINPUT_RESULT_DIR" \
      --max_new_tokens_init 8192 \
      --think_mode true \
      --reasoning_model true \
      --temperature 0.0 \
      --debug false \
      > logs/${DATASET}_qwen3-14b-sft-thinkinput.log 2>&1
    echo "[Stage 4] $DATASET eval done."
done

# 4.3 关闭 vLLM
kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null || true

# 4.4 计算 metrics
cd ${PROJECT_ROOT}
EVAL_METRICS="${EVAL_DIR}/src/eval_metrics.py"
QRELS_BASE="${EVAL_DIR}/anserini-tools"
EVAL_OUTPUT="${EVAL_DIR}/eval_results"
MODEL_SUBFOLDER="sft-thinkinput"

for DATASET in DL BRIGHT; do
    RESULT_SUBDIR="${THINKINPUT_RESULT_DIR}/tf_think_${DATASET}_yesno_only/${MODEL_SUBFOLDER}/think"
    if [ "$DATASET" == "DL" ]; then
        QRELS_DIR="$QRELS_BASE"
        CONFIG_FILE="${EVAL_DIR}/src/dl_config.json"
    else
        QRELS_DIR="$QRELS_BASE/BRIGHT"
        CONFIG_FILE="${EVAL_DIR}/src/bright_config.json"
    fi
    if [ -d "$RESULT_SUBDIR" ]; then
        echo "[Stage 4] Computing metrics for $DATASET..."
        python $EVAL_METRICS \
          --result_dir "$RESULT_SUBDIR" \
          --qrels_dir "$QRELS_DIR" \
          --config "$CONFIG_FILE" \
          --output_dir "$EVAL_OUTPUT" \
          > logs/thinkinput_14B/metrics_${DATASET}.log 2>&1
    else
        echo "[WARN] Result dir not found: $RESULT_SUBDIR"
    fi
done

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  ALL DONE: $(date)"
echo "║  ThinkOnly:  $MODEL_THINKONLY"
echo "║  ThinkInput: $MODEL_THINKINPUT"
echo "║  TestThink:  $INPUT_WITH_THINK_DIR"
echo "║  Results:    $THINKINPUT_RESULT_DIR"
echo "╚══════════════════════════════════════════════════════════╝"
