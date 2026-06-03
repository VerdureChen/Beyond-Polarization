import os
import json
import math
import time
import traceback
import re
from pathlib import Path
import argparse
from transformers import AutoTokenizer, AutoConfig
from openai import OpenAI
import openai
from joblib import Parallel, delayed
from tqdm_joblib import tqdm_joblib

# 确保 call_vllm.py 在同目录下，或者在 PYTHONPATH 中
try:
    from call_vllm import call_vllm_api
except ImportError:
    print("Error: call_vllm.py not found. Please ensure it is in the same directory.")
    exit(1)

# ================= 工具函数 =================

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def softmax(logits):
    max_logit = max(logits)
    exps = [math.exp(l - max_logit) for l in logits]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps]

def get_model_short_name(model_path):
    parts = model_path.rstrip('/').split(os.sep)
    if parts[-1].startswith('checkpoint-'):
        return parts[-3]
    else:
        return parts[-1]

def get_model_type(model_path):
    parts = model_path.rstrip('/').split(os.sep)
    if parts[-1].startswith('checkpoint-'):
        return parts[-3]
    else:
        return parts[-1]

def get_max_model_tokens(model_path):
    try:
        config = AutoConfig.from_pretrained(model_path)
        if hasattr(config, "max_position_embeddings"):
            return config.max_position_embeddings
        elif hasattr(config, "n_positions"):
            return config.n_positions
        elif hasattr(config, "seq_length"):
            return config.seq_length
        else:
            return 40960
    except Exception as e:
        print(f"Warning: cannot load model config from {model_path}, use default 40960")
        return 40960

# ================= 核心解析逻辑 =================

def parse_yesno(top_logprob_dict):
    """
    解析 true/false 的概率分布 (增强版：暴力清洗 Token)
    """
    # 扩充匹配词表
    YES_CONCEPTS = {'true', 'yes', 't', 'y', 'correct'}
    NO_CONCEPTS = {'false', 'no', 'f', 'n', 'incorrect'}
    
    yes_logit = -float('inf')
    no_logit = -float('inf')
    
    if not top_logprob_dict: 
        return {'yes': 0.5, 'no': 0.5}
        
    min_val = min(top_logprob_dict.values()) - 10
    
    for token, logit in top_logprob_dict.items():
        # === [修改] 暴力清洗 Token ===
        # 1. 去掉 Ġ (RoBERTa/GPT style space)
        # 2. 去掉   (SentencePiece style space)
        # 3. 去掉 \n, \r
        # 4. 转小写
        normalized_token = token.replace('Ġ', '').replace(' ', '').replace('\n', '').replace('\r', '').strip().lower()
        
        if normalized_token in YES_CONCEPTS:
            yes_logit = max(yes_logit, logit)
        elif normalized_token in NO_CONCEPTS:
            no_logit = max(no_logit, logit)
            
    if yes_logit == -float('inf'): yes_logit = min_val
    if no_logit == -float('inf'): no_logit = min_val
    
    # 如果两个都没找到，返回 None，方便外层判断是否需要 fallback
    if yes_logit == min_val and no_logit == min_val:
        return None 
        
    scores = softmax([yes_logit, no_logit])
    return {'yes': scores[0], 'no': scores[1]}

def parse_score_logits(top_logprob_dict):
    """
    解析 0-4 分数的概率分布。
    返回 {'0': p0, '1': p1, '2': p2, '3': p3, '4': p4}
    """
    TARGETS = {'0', '1', '2', '3', '4'}
    logits_map = {k: -float('inf') for k in TARGETS}
    
    if not top_logprob_dict:
        return {k: 0.2 for k in TARGETS}

    min_val = min(top_logprob_dict.values()) - 10

    for token, logit in top_logprob_dict.items():
        normalized_token = token.lstrip('Ġ ').strip()
        if normalized_token in TARGETS:
            logits_map[normalized_token] = max(logits_map[normalized_token], logit)
    
    logit_list = []
    keys = ['0', '1', '2', '3', '4']
    for k in keys:
        if logits_map[k] == -float('inf'):
            logit_list.append(min_val)
        else:
            logit_list.append(logits_map[k])
            
    probs = softmax(logit_list)
    return {k: p for k, p in zip(keys, probs)}

def get_next_token_probs(response_stream, tokenizer, think_mode=False, debug=False):
    """
    流式解析函数。
    """
    buffer_tokens = []
    
    score_result = None
    answer_result = None
    
    found_score = False
    found_answer = False

    for chunk in response_stream:
        if not isinstance(chunk, tuple) or len(chunk) < 2 or chunk[0] != "choices":
            continue
        
        choices = chunk[1]
        if not choices: continue
        choice = choices[0]
        if not hasattr(choice, 'logprobs') or choice.logprobs is None: continue

        tokens = choice.logprobs.tokens
        top_logprobs = choice.logprobs.top_logprobs

        for i, token in enumerate(tokens):
            # print(token)
            text_prev = tokenizer.convert_tokens_to_string(buffer_tokens)
            cleaned_prev = text_prev.rstrip()

            # 检查 <score> 标签
            if not found_score and cleaned_prev.endswith("<score>"):
                top_logprob_dict = top_logprobs[i] if top_logprobs and i < len(top_logprobs) else {}
                score_result = parse_score_logits(top_logprob_dict)
                found_score = True
                if debug: print(f"[DEBUG] Found <score> target token: '{token}'")

            # 检查 <answer> 标签
            if not found_answer:
                if cleaned_prev.endswith("<answer>") or cleaned_prev.endswith("<answer"):
                    top_logprob_dict = top_logprobs[i] if top_logprobs and i < len(top_logprobs) else {}
                    answer_result = parse_yesno(top_logprob_dict)
                    found_answer = True
                    if debug: print(f"[DEBUG] Found <answer> target token: '{token}'")

            buffer_tokens.append(token)
            
    final_text = tokenizer.convert_tokens_to_string(buffer_tokens)
    return score_result, answer_result, final_text

# ================= Prompt 构建 =================

def build_completion_prompt(
    input_text: str,
    system_prompt: str,
    tokenizer,
    max_model_tokens: int = 40960,
    reserved_tokens: int = 1024,
    think_mode: bool = True,
    reasoning_model: bool = True,
    try_num: int = 2
) -> str:
    im_start = "<|im_start|>"
    im_end = "<|im_end|>"
    
    sys_part = f"{im_start}system\n{system_prompt}{im_end}\n"
    user_part = f"{im_start}user\n"
    user_end = f"{im_end}\n"
    
    if reasoning_model:
        # 强制开启 <think>，但不闭合，让模型生成内容
        if think_mode:
            assist_part = f"{im_start}assistant\n<think>\n"
        else:
            assist_part = f"{im_start}assistant\n<think>\n\n</think>"
    else:
        assist_part = f"{im_start}assistant\n"
        
    fixed_prompt_str = sys_part + user_part + user_end + assist_part
    fixed_tokens = len(tokenizer.encode(fixed_prompt_str))
    
    max_input_tokens = max_model_tokens - reserved_tokens - fixed_tokens
    input_tokens = tokenizer.encode(input_text)
    if len(input_tokens) > max_input_tokens:
        input_tokens = input_tokens[:max_input_tokens]
    truncated_input = tokenizer.decode(input_tokens)
    
    completion_prompt = (
        sys_part + 
        user_part + truncated_input + user_end + 
        assist_part
    )
    
    return completion_prompt, len(tokenizer.encode(completion_prompt))

# ================= 主处理逻辑 (已适配测试脚本) =================

def deal(
    item,
    model_short_name,
    file_path,
    tokenizer,
    system_prompt,
    client,
    max_model_tokens,
    max_new_tokens_init,
    temperature=0.0,
    think_mode=True,
    reasoning_model=True,
    debug=False
):
    max_try_retry = 1 if debug else 5
    max_tokens = max_model_tokens
    max_new_tokens = max_new_tokens_init

    def _fill_fail(_item, resp_text='error'):
        _item['response'] = resp_text
        _item['think'] = ""
        # 内部调试字段
        _item['score_logits_val'] = 0.5
        _item['answer_logits_val'] = 0.5
        _item['combined_val'] = 0.5
        
        # === [关键适配] 测试脚本需要的字段 ===
        # 测试脚本会读取 predicted_label_avg 并除以 4.0，所以这里给 2.0 (中性)
        _item['predicted_label_avg'] = 2.0  
        # 测试脚本会读取 predicted_yesno_score 作为概率
        _item['predicted_yesno_score'] = 0.5 
        return _item

    for attempt in range(1, max_try_retry + 1):
        try:
            completion_prompt, prompt_token = build_completion_prompt(
                input_text=item['input'],
                system_prompt=system_prompt,
                tokenizer=tokenizer,
                max_model_tokens=max_tokens,
                reserved_tokens=max_new_tokens,
                think_mode=think_mode,
                reasoning_model=reasoning_model,
                try_num=attempt - 1,
            )
            
            if debug:
                print(f"\n[DEBUG] Prompt (truncated): ...{completion_prompt[-200:]}")

            response_stream = call_vllm_api(
                client,
                task="completion",
                model='rele_pointwise',
                prompt=completion_prompt,
                max_tokens=min(max_tokens - prompt_token, max_new_tokens),
                temperature=temperature,
                extra_body={"logprobs": 20}
            )
            
            response_chunks = list(response_stream)

            score_probs, answer_probs, response_text = get_next_token_probs(
                response_chunks, tokenizer, think_mode=think_mode, debug=debug
            )

            if score_probs is None and answer_probs is None:
                if attempt < max_try_retry and not debug:
                    continue
                else:
                    _fill_fail(item, resp_text=response_text)
            else:
                # 重构完整的 Response 字符串
                full_response_text = response_text
                if reasoning_model and not response_text.strip().startswith("<think>"):
                    full_response_text = "<think>\n" + response_text
                
                # 提取 Think 内容
                think_content = ""
                match_think = re.search(r"<think>(.*?)</think>", full_response_text, re.DOTALL)
                if match_think:
                    think_content = match_think.group(1).strip()
                elif reasoning_model:
                    if "</think>" in full_response_text:
                        think_content = full_response_text.split("</think>")[0].replace("<think>", "").strip()
                    else:
                        think_content = full_response_text.replace("<think>", "").strip()

                # === 核心计算逻辑 ===
                
                # 1. Score Logits (0-4 分数)
                raw_score_val = 2.0 # 默认值
                if score_probs:
                    # 计算 0-4 的期望值
                    raw_score_val = sum(float(k) * v for k, v in score_probs.items())
                
                val_score_weighted = raw_score_val / 5.0 # 归一化到 0-1

                # 2. Answer Logits (Yes/No 概率)
                val_answer_weighted = 0.5
                if answer_probs:
                    val_answer_weighted = answer_probs.get('yes', 0.0)

                # 3. 二者均值 (仅作参考)
                val_combined = (val_score_weighted + val_answer_weighted) / 2.0

                # === 写入结果 ===
                item['response'] = full_response_text 
                item['think'] = think_content
                
                # === [关键适配] 写入测试脚本需要的 Key ===
                # 测试脚本逻辑: label_score = float(item['predicted_label_avg']) / 4.0
                item['predicted_label_avg'] = raw_score_val 
                
                # 测试脚本逻辑: yesno_score = float(item['predicted_yesno_score'])
                item['predicted_yesno_score'] = val_answer_weighted 
                # ========================================

                # 保留旧字段
                item['score_logits_val'] = val_score_weighted
                item['answer_logits_val'] = val_answer_weighted
                item['combined_val'] = val_combined

                if debug:
                    print(f"[DEBUG] Full Response: {full_response_text[:200]}...")
                    print(f"[DEBUG] Think Content: {think_content[:100]}...")
                    print(f"[DEBUG] Score Probs: {score_probs}")
                    print(f"[DEBUG] Raw Score (0-4): {raw_score_val:.4f}")
                    print(f"[DEBUG] Answer Probs: {answer_probs}")
                    print(f"[DEBUG] Yes Prob: {val_answer_weighted:.4f}")

            if not debug:
                with open(file_path, "a+", encoding="utf8") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f.flush()
            break

        except Exception as e:
            msg = str(e)
            if 'InvalidRequestError' in msg and 'maximum context' in msg:
                max_new_tokens += 1024
                if attempt < max_try_retry: continue
            elif 'JSONDecodeError' in msg:
                if attempt < max_try_retry: continue
            
            traceback.print_exc()
            _fill_fail(item, resp_text=f'error: {msg}')
            if not debug:
                with open(file_path, "a+", encoding="utf8") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f.flush()
            break

# ================= 文件与参数处理 =================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, required=True, help='模型路径')
    parser.add_argument('--api_key', type=str, default='any-string', help='API KEY')
    parser.add_argument('--api_base', type=str, default='http://localhost:8118/v1', help='API BASE')
    parser.add_argument('--input_dir', type=str, required=True, help='输入jsonl目录')
    parser.add_argument('--result_dir', type=str, default='../result', help='结果根目录')
    parser.add_argument('--max_new_tokens_init', type=int, default=1024, help='初始生成token数')
    parser.add_argument('--workers', type=int, default=64, help='并发数')
    parser.add_argument('--think_mode', type=str2bool, default=False)
    parser.add_argument('--reasoning_model', type=str2bool, default=False)
    parser.add_argument('--debug', type=str2bool, default=False)
    parser.add_argument('--temperature', type=float, default=0.0, help='采样温度')
    return parser.parse_args()

def list_jsonl_files(dir_path):
    p = Path(dir_path)
    return [str(f.resolve()) for f in p.glob("*.jsonl")]

def main():
    args = parse_args()
    
    model_short_name = get_model_short_name(args.model_name)
    model_type = get_model_type(args.model_name)
    
    input_dir_last = os.path.basename(os.path.normpath(args.input_dir))
    result_dir = os.path.join(args.result_dir, input_dir_last, model_type)
    think_type = 'think' if args.think_mode else 'no_think'
    os.makedirs(os.path.join(result_dir, think_type), exist_ok=True)
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    max_model_tokens = get_max_model_tokens(args.model_name)
    
    openai.api_key = args.api_key
    openai.api_base = args.api_base
    print(f"Model: {args.model_name}")
    print(f"API Base: {args.api_base}")
    client = OpenAI(api_key=args.api_key, base_url=args.api_base)
    
    system_prompt = ''
    
    jsonl_list = list_jsonl_files(args.input_dir)
    print(f"list:{jsonl_list}")
    for input_file_name in jsonl_list:
        base_name = os.path.basename(input_file_name)
        dataset_name = os.path.splitext(base_name)[0].split('.')[0]
        print(input_file_name)
        with open(input_file_name, 'r', encoding='utf-8') as f:
            L = f.readlines()
        input_data = [json.loads(i) for i in L]
        
        if not input_data:
            continue
            
        task_type = input_data[0].get('task_type', 'unknown')
        
        file_path = os.path.join(result_dir, think_type, f"{dataset_name}.{model_short_name}_{task_type}_{think_type}.jsonl")
        
        if not os.path.exists(file_path):
            with open(file_path, 'w') as f: pass
            
        with open(file_path, 'r', encoding='utf-8') as f:
            L_done = f.readlines()
        
        finish_id = set()
        if len(L_done) > 0:
            try:
                finish_id = {str(json.loads(i).get('qid')) + '#' + str(json.loads(i).get('docid')) for i in L_done}
            except:
                pass 
                
        input_list = [i for i in input_data if str(i.get('qid')) + '#' + str(i.get('docid')) not in finish_id]
        
        print(f"Dataset: {dataset_name}")
        print(f"Total: {len(input_data)}, Finished: {len(finish_id)}, Remaining: {len(input_list)}")
        print('***************')
        
        if len(input_list) == 0:
            continue
            
        if args.debug:
            print(args)
            deal(input_list[0], model_short_name, file_path, tokenizer, system_prompt, client,
                max_model_tokens, args.max_new_tokens_init, args.temperature, args.think_mode, args.reasoning_model, args.debug)
            break
        else:
            with tqdm_joblib(desc="Processing", total=len(input_list)):
                Parallel(n_jobs=args.workers, prefer="threads")(
                    [delayed(deal)(
                        x, model_short_name, file_path, tokenizer, system_prompt, client,
                        max_model_tokens, args.max_new_tokens_init, args.temperature, args.think_mode, args.reasoning_model, args.debug
                    ) for x in input_list]
                )

if __name__ == "__main__":
    main()