#!/usr/bin/env python3
"""
step1_filter_worker.py - 32B 采样过滤 (binary: Answer true/false)
参照 data_scripts/filter_data.py 的逻辑
"""
import json, re, os, torch
from multiprocessing import freeze_support


ANSWER_RE = re.compile(r"Answer:\s*(true|false)", re.IGNORECASE)


def extract_answer(text):
    if not text:
        return None
    match = ANSWER_RE.search(text)
    return match.group(1).lower() if match else None


def main():
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    MODEL_PATH = os.environ["MODEL_PATH"]
    DATA_PATH = os.environ["RAW_DATA_PATH"]
    OUTPUT_PATH = os.environ["SHARD_FILTER_OUTPUT"]
    CORRECT_SAMPLES_PATH = os.environ["SHARD_CORRECT"]
    N_SAMPLES = int(os.environ["N_SAMPLES"])
    MIN_CORRECT = int(os.environ["MIN_CORRECT"])
    MAX_CORRECT = int(os.environ["MAX_CORRECT"])
    SHARD_ID = int(os.environ["SHARD_ID"])
    SHARD_TOTAL = int(os.environ["SHARD_TOTAL"])
    GPU_MEM_UTIL = float(os.environ.get("FILTER_GPU_MEM_UTIL", "0.95"))
    MAX_MODEL_LEN = int(os.environ.get("FILTER_MAX_MODEL_LEN", "4096"))
    TP_SIZE = int(os.environ.get("FILTER_TP", "8"))

    print(f"[Step1] Loading data from {DATA_PATH}...")
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict):
        for k in ("data", "items", "records", "examples"):
            if k in data and isinstance(data[k], list):
                data = data[k]
                break

    # Shard slicing
    total_len = len(data)
    shard_size = total_len // SHARD_TOTAL
    start_idx = SHARD_ID * shard_size
    end_idx = total_len if SHARD_ID == SHARD_TOTAL - 1 else (SHARD_ID + 1) * shard_size
    data = data[start_idx:end_idx]
    print(f"[Step1] Shard {SHARD_ID}/{SHARD_TOTAL}: items [{start_idx}:{end_idx}] = {len(data)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    prompts, ground_truths, valid_indices = [], [], []
    for idx, item in enumerate(data):
        gt_label = extract_answer(item.get('output', ''))
        if gt_label is None:
            continue
        ground_truths.append(gt_label)
        valid_indices.append(idx)
        user_content = (item.get('instruction', '') + "\n" + item.get('input', '')).strip()
        messages = [{"role": "user", "content": user_content}]
        try:
            text_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            text_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(text_prompt)

    print(f"[Step1] Valid samples: {len(prompts)}")

    gpu_count = torch.cuda.device_count()
    print(f"[Step1] GPUs: {gpu_count}, TP: {TP_SIZE}, initializing vLLM...")

    llm = LLM(model=MODEL_PATH, trust_remote_code=True, tensor_parallel_size=TP_SIZE,
               gpu_memory_utilization=GPU_MEM_UTIL, max_model_len=MAX_MODEL_LEN)
    sampling_params = SamplingParams(n=N_SAMPLES, temperature=1.0, top_p=0.95, max_tokens=4096,
                                      stop=["<|eot_id|>", "</s>", "<|im_end|>"])

    print(f"[Step1] Running inference ({len(prompts)} prompts × {N_SAMPLES} samples)...")

    # 分批推理
    BATCH_SIZE = 5000
    filtered_data, correct_samples = [], []
    stats = {"all_correct": 0, "all_wrong": 0, "kept": 0}
    shown_examples = 0
    MAX_SHOW = 3

    for batch_start in range(0, len(prompts), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]

        print(f"\n  [Step1] Batch {batch_start//BATCH_SIZE + 1}: inferring [{batch_start}:{batch_end}]...")
        batch_outputs = llm.generate(batch_prompts, sampling_params)

        for i, output in enumerate(batch_outputs):
            global_i = batch_start + i
            original_idx = valid_indices[global_i]
            gt = ground_truths[global_i]
            correct_count = 0
            for sample in output.outputs:
                pred_label = extract_answer(sample.text)
                if pred_label == gt:
                    correct_count += 1
                    correct_samples.append({
                        "instruction": data[original_idx]['instruction'],
                        "input": data[original_idx]['input'],
                        "output": sample.text,
                        "ground_truth": gt
                    })
            if correct_count == N_SAMPLES:
                stats["all_correct"] += 1
            elif correct_count == 0:
                stats["all_wrong"] += 1
            else:
                stats["kept"] += 1
            if MIN_CORRECT <= correct_count <= MAX_CORRECT:
                filtered_data.append(data[original_idx])

            # 展示前几条
            if shown_examples < MAX_SHOW:
                shown_examples += 1
                print(f"\n  ╔══ Sample #{shown_examples} (idx={original_idx}, GT={gt}, correct={correct_count}/{N_SAMPLES}) ══")
                print(f"  ║ Input: {data[original_idx].get('input', '')[:120]}...")
                print(f"  ║ Generated output[0] (truncated):")
                sample_text = output.outputs[0].text[:300]
                for line in sample_text.split('\n')[:8]:
                    print(f"  ║   {line}")
                print(f"  ╚══════════════════════════════════════════")

        total_processed = batch_end
        print(f"  [Step1] Progress: {total_processed}/{len(prompts)} | easy={stats['all_correct']} hard={stats['all_wrong']} kept={len(filtered_data)}")

    print(f"\n{'='*50}")
    print(f"[Step1] DONE! Shard {SHARD_ID}/{SHARD_TOTAL}")
    print(f"  Total processed: {len(prompts)}")
    print(f"  Too Easy (all {N_SAMPLES} correct): {stats['all_correct']}")
    print(f"  Too Hard (0 correct):        {stats['all_wrong']}")
    print(f"  Kept ({MIN_CORRECT}-{MAX_CORRECT} correct):         {stats['kept']}")
    print(f"  Filtered output size:         {len(filtered_data)}")
    print(f"  Correct samples:              {len(correct_samples)}")
    print(f"{'='*50}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, indent=2, ensure_ascii=False)
    print(f"[Step1] Saved: {OUTPUT_PATH}")

    with open(CORRECT_SAMPLES_PATH, 'w', encoding='utf-8') as f:
        json.dump(correct_samples, f, indent=2, ensure_ascii=False)
    print(f"[Step1] Saved: {CORRECT_SAMPLES_PATH}")


if __name__ == '__main__':
    freeze_support()
    main()
