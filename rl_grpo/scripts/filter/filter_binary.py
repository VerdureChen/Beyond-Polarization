import json
import re
import os
import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# ================= 配置区域 =================
# 请根据实际情况修改模型路径
MODEL_PATH = "${SFT_CKPT_DIR}/qwen3-0.6b/full/sft-new-think-gemini30wmoretag-notoken" 

# 输入数据路径
DATA_PATH = "${SFT_DATA_DIR}/sampled_subset_gemini_30w_more_filtered.json" 

# 输出路径
OUTPUT_PATH = "${FILTER_OUTPUT_DIR}/0.6B_sft-new-think-gemini30wmoretag-binary.json"
DEBUG_FILE = "${FILTER_OUTPUT_DIR}/debug_0.6B_sft-new-think-gemini30wmoretag-binary.json"

# --- 测试配置 ---
TEST_MODE = True        # 是否开启测试模式
TEST_LIMIT = 100         # 测试模式下推理的样本数量
# -------------------

N_SAMPLES = 8            # 每个样本采样 8 次
MIN_CORRECT = 2          # 至少对 2 次
MAX_CORRECT = 6          # 至多对 6 次 (保留模型感到"困惑"的样本)
# ===========================================

# 【修改点1】预编译正则，匹配 <answer> true/false </answer>，忽略大小写和空白
ANSWER_RE = re.compile(r"<answer>\s*(true|false)\s*</answer>", re.IGNORECASE)

def extract_answer(text):
    """
    从文本中提取 <answer> 标签内的 true 或 false。
    返回统一的小写字符串 'true' 或 'false'，如果没有匹配则返回 None。
    """
    if not text:
        return None
    match = ANSWER_RE.search(text)
    if match:
        # 获取捕获组内容并转为小写，例如 "True" -> "true"
        return match.group(1).lower() 
    return None

def main():
    print(f"Loading data from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: 文件 {DATA_PATH} 不存在。")
        return

    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, dict):
        for k in ["data", "items", "records", "examples"]:
            if k in data and isinstance(data[k], list):
                data = data[k]
                break

    if TEST_MODE:
        print(f"⚠️ TEST MODE ON: Limiting data to first {TEST_LIMIT} samples.")
        data = data[:TEST_LIMIT]

    # 1. 准备 Prompts
    prompts = []
    ground_truths = []
    valid_indices = [] 
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    print("Preparing prompts and extracting Ground Truths (Binary)...")
    
    for idx, item in enumerate(data):
        # 【修改点2】提取 Ground Truth (true/false)
        gt_answer = extract_answer(item.get('output', ''))
        
        # 如果原始数据里没有 <answer> 标签，跳过
        if gt_answer is None:
            continue
            
        ground_truths.append(gt_answer)
        valid_indices.append(idx)

        user_content = (item.get('instruction', '') + "\n" + item.get('input', '')).strip()
        messages = [{"role": "user", "content": user_content}]
        
        try:
            text_prompt = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
        except Exception:
            text_prompt = f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
            
        prompts.append(text_prompt)

    print(f"Total valid samples (with GT <answer>) to process: {len(prompts)}")

    if len(prompts) == 0:
        print("No valid samples found. Check regex or data format.")
        return

    # 2. 初始化 vLLM
    gpu_count = torch.cuda.device_count()
    print(f"Detected {gpu_count} GPUs. Initializing vLLM...")

    llm = LLM(
        model=MODEL_PATH, 
        trust_remote_code=True, 
        tensor_parallel_size=gpu_count,
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        enforce_eager=True
    )

    sampling_params = SamplingParams(
        n=N_SAMPLES,
        temperature=1.0, 
        top_p=0.95,
        max_tokens=1024, 
        stop=["<|eot_id|>", "</s>", "<|im_end|>"]
    )

    # 3. 批量推理
    print("Running inference...")
    outputs = llm.generate(prompts, sampling_params)

    # 4. 评估、过滤与样例收集
    filtered_data = []
    # 增加 boundary_discarded 统计，解决计数不一致问题
    stats = {"all_correct": 0, "all_wrong": 0, "kept": 0, "boundary_discarded": 0}
    
    examples = {
        "all_correct": [], 
        "all_wrong": [],   
        "kept": []         
    }

    print("Evaluating and collecting examples...")
    for i, output in enumerate(outputs):
        original_idx = valid_indices[i]
        gt = ground_truths[i] # 这里是 'true' 或 'false'
        
        correct_count = 0
        sample_details = [] 
        
        for sample in output.outputs:
            pred_text = sample.text
            pred_answer = extract_answer(pred_text)
            
            # 【修改点3】比对逻辑：预测存在 且 字符串相等 (都是小写)
            is_correct = (pred_answer is not None) and (pred_answer == gt)
            
            if is_correct:
                correct_count += 1
            
            if len(examples["kept"]) < 3: 
                sample_details.append({
                    "pred_answer": pred_answer,
                    "is_correct": is_correct,
                    "text_snippet": pred_text[:200] 
                })

        # 【修改点4】修复统计逻辑，确保 kept 数量和 save 数量一致
        category = ""
        
        if correct_count == N_SAMPLES:
            stats["all_correct"] += 1
            category = "all_correct"
            
        elif correct_count == 0:
            stats["all_wrong"] += 1
            category = "all_wrong"
            
        elif MIN_CORRECT <= correct_count <= MAX_CORRECT:
            # 只有满足这个范围才算 kept 并保存
            stats["kept"] += 1
            category = "kept"
            
            item_to_save = data[original_idx].copy()
            if "extra_info" not in item_to_save:
                item_to_save["extra_info"] = {}
            # 记录一致性分数，例如 "4/8"
            item_to_save["extra_info"]["consistency_score"] = f"{correct_count}/{N_SAMPLES}"
            item_to_save["extra_info"]["gt_answer"] = gt
            filtered_data.append(item_to_save)
            
        else:
            # 处理 correct_count 为 1 或 7 的情况 (如果 N=8, MIN=2, MAX=6)
            stats["boundary_discarded"] += 1
            category = "boundary_discarded"

        # 收集 Debug 样例
        if category in examples and len(examples[category]) < 2:
            examples[category].append({
                "input_idx": original_idx,
                "ground_truth": gt,
                "correct_count": f"{correct_count}/{N_SAMPLES}",
                "instruction": data[original_idx].get('instruction', ''), 
                "input": data[original_idx].get('input', ''),
                "samples": sample_details
            })

    # 5. 输出统计与保存
    print("="*40)
    print(f"Processing Complete (Test Mode: {TEST_MODE})")
    print(f"Total Valid Inputs: {len(prompts)}")
    print(f"Stats (Binary Consistency Check):")
    print(f"  🟢 Too Easy (All {N_SAMPLES} match GT): {stats['all_correct']}")
    print(f"  🔴 Too Hard (0 match GT):       {stats['all_wrong']}")
    print(f"  🟡 Kept ({MIN_CORRECT}-{MAX_CORRECT} match GT):     {stats['kept']}")
    print(f"  ⚪ Discarded (Boundary 1 or {N_SAMPLES-1}): {stats['boundary_discarded']}")
    print("="*40)

    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_PATH)) or ".", exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, indent=2, ensure_ascii=False)
    print(f"Filtered data saved to {OUTPUT_PATH} (Count: {len(filtered_data)})")

    os.makedirs(os.path.dirname(os.path.abspath(DEBUG_FILE)) or ".", exist_ok=True)
    with open(DEBUG_FILE, 'w', encoding='utf-8') as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    print(f"Debug examples saved to {DEBUG_FILE}")

if __name__ == "__main__":
    main()