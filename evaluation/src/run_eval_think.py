import os
import json
import math
import time
import traceback
from pathlib import Path
import argparse
from transformers import AutoTokenizer, AutoConfig
from openai import OpenAI
import openai
from joblib import Parallel, delayed
from tqdm_joblib import tqdm_joblib

from call_vllm import call_vllm_api  # 确保 call_vllm.py 在同目录下

def inspect_token_stream(response_stream, tokenizer):
    """
    一个纯粹的诊断函数，用于打印每个token的详细信息。
    """
    print("\n--- [START TOKEN STREAM INSPECTION] ---")
    buffer_tokens = []
    
    for chunk_idx, chunk in enumerate(response_stream):
        if not isinstance(chunk, tuple) or len(chunk) < 2 or chunk[0] != "choices":
            continue
        
        choices = chunk[1]
        if not choices: continue
        choice = choices[0]
        if not hasattr(choice, 'logprobs') or choice.logprobs is None: continue

        tokens = choice.logprobs.tokens
        top_logprobs = choice.logprobs.top_logprobs

        for i, token in enumerate(tokens):
            buffer_tokens.append(token)
            text_so_far = tokenizer.convert_tokens_to_string(buffer_tokens)
            
            # 获取当前token的logprobs字典
            current_top_logprobs = top_logprobs[i] if top_logprobs and i < len(top_logprobs) else {}
            
            # 打印详细信息
            print(f"Token #{len(buffer_tokens):<3} | Raw Token: {repr(token):<15} | Text So Far: '{text_so_far}'")
            # 只打印我们关心的 'true' 和 'false' 的 logprob
            true_logp = current_top_logprobs.get('true', 'N/A')
            false_logp = current_top_logprobs.get('false', 'N/A')
            print(f"          -> Top Logprobs: {{'true': {true_logp}, 'false': {false_logp}, ...}}")
            print("-" * 20)

            # 在看到 'false' 或 'true' 后多打印几个token然后停止，避免刷屏
            if token.strip() in ['true', 'false'] and len(buffer_tokens) > 5:
                print("--- [FOUND TARGET TOKEN, INSPECTION ENDING SOON] ---")
                # return # 如果只想看到第一次出现就取消注释

    print("--- [END TOKEN STREAM INSPECTION] ---")
    final_text = tokenizer.convert_tokens_to_string(buffer_tokens)
    return None, None, final_text


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, required=True, help='模型路径')
    parser.add_argument('--api_key', type=str, default='any-string', help='API KEY')
    parser.add_argument('--api_base', type=str, default='http://localhost:8113/v1', help='API BASE')
    parser.add_argument('--input_dir', type=str, required=True, help='输入jsonl目录')
    parser.add_argument('--result_dir', type=str, default='../result', help='结果根目录')
    parser.add_argument('--max_new_tokens_init', type=int, default=1024, help='初始生成token数')
    parser.add_argument('--workers', type=int, default=64, help='并发数')
    parser.add_argument('--think_mode', type=str2bool, default=False)
    parser.add_argument('--reasoning_model', type=str2bool, default=False)
    parser.add_argument('--debug', type=str2bool, default=False)
    parser.add_argument('--temperature', type=float, default=0.0, help='采样温度')
    return parser.parse_args()

def get_model_short_name(model_path):
    # 如果最后一段是checkpoint-xxx，则取倒数第二段，否则取最后一段
    parts = model_path.rstrip('/').split(os.sep)
    if parts[-1].startswith('checkpoint-'):
        return parts[-3]
    else:
        return parts[-1]

def get_model_type(model_path):
    # 取倒数第三段（如 rearanker_msmarco_only_cot_sft-qwen3-0.6B）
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
            return 40960  # fallback
    except Exception as e:
        print(f"Warning: cannot load model config from {model_path}, use default 40960")
        return 40960

def softmax(logits):
    max_logit = max(logits)
    exps = [math.exp(l - max_logit) for l in logits]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps]

def get_logit(top_logprob_dict, candidates, fallback):
    for token in candidates:
        if token in top_logprob_dict:
            return top_logprob_dict[token]
    return fallback

def parse_yesno(top_logprob_dict):
    YES_CONCEPTS = {'true', 'yes'}
    NO_CONCEPTS = {'false', 'no'}
    yes_logit = -float('inf')
    no_logit = -float('inf')
    if not top_logprob_dict: return {'yes': 0.5, 'no': 0.5}
    for token, logit in top_logprob_dict.items():
        normalized_token = token.lstrip('Ġ ').lower()
        if normalized_token in YES_CONCEPTS:
            yes_logit = max(yes_logit, logit)
        elif normalized_token in NO_CONCEPTS:
            no_logit = max(no_logit, logit)
    if yes_logit == -float('inf'):
        yes_logit = min(top_logprob_dict.values()) - 10
    if no_logit == -float('inf'):
        no_logit = min(top_logprob_dict.values()) - 10
        
    scores = softmax([yes_logit, no_logit])
    return {'yes': scores[0], 'no': scores[1]}

def parse_label(top_logprob_dict, target_label_tokens_str):
    min_logprob = min(top_logprob_dict.values()) if top_logprob_dict else -100
    logits = []
    for num_str in target_label_tokens_str:
        logp = top_logprob_dict.get(num_str, min_logprob-10)
        logits.append(logp)
    probs = softmax(logits)
    return {int(num): prob for num, prob in zip(target_label_tokens_str, probs)}

# ====================== 最终稳健版本 ======================
def get_next_token_probs(response_stream, tokenizer, think_mode=False, debug=False):
    buffer_tokens = []
    
    # 我们只关心答案的开头部分，不再依赖完整的token
    ANSWER_MARKER = "Answer:"
    
    # 将“是”和“否”的概念小写化
    YES_CONCEPTS = {'true', 'yes'}
    NO_CONCEPTS = {'false', 'no'}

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
            # 将当前收到的token添加到缓冲区
            buffer_tokens.append(token)
            
            # 构造出到目前为止的完整文本
            text_so_far = tokenizer.convert_tokens_to_string(buffer_tokens)
            
            # 清理文本，以进行可靠的检查
            # .rstrip() 去掉末尾的空格、换行等
            cleaned_text = text_so_far.rstrip()
            
            # ========= 核心逻辑变更 =========
            # 1. 找到 "Answer:" 标记在清理后文本中的位置
            try:
                answer_marker_pos = cleaned_text.rindex(ANSWER_MARKER)
            except ValueError:
                # 如果找不到 "Answer:"，说明还没到答案部分，继续循环
                continue

            # 2. 提取 "Answer:" 后面的部分
            # len(ANSWER_MARKER) 是为了跳过 "Answer:" 本身
            potential_answer_part = cleaned_text[answer_marker_pos + len(ANSWER_MARKER):].strip()

            # 3. 检查这部分是否以 "是" 或 "否" 的概念开头
            if any(potential_answer_part.lower().startswith(c) for c in YES_CONCEPTS) or \
               any(potential_answer_part.lower().startswith(c) for c in NO_CONCEPTS):
                
                top_logprob_dict = top_logprobs[i] if top_logprobs and i < len(top_logprobs) else {}
                yesno_result = parse_yesno(top_logprob_dict)
                
                # 成功解析，函数返回
                return None, yesno_result, text_so_far

    # 如果整个循环走完都没返回，说明解析失败
    # 返回 None, None, final_text，确保 final_text 被返回
    final_text = tokenizer.convert_tokens_to_string(buffer_tokens)
    return None, None, final_text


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
    if think_mode:
        fixed_prompt = (
            "<|im_start|>system\n"
            + system_prompt + "\n"
            + "<|im_end|>\n"
            + "<|im_start|>user\n"
            + "\n<|im_end|>\n"
            + "<|im_start|>assistant\n"
        )
    else:
        if reasoning_model:
            fixed_prompt = (
                "<|im_start|>system\n"
                + system_prompt + "\n"
                + "<|im_end|>\n"
                + "<|im_start|>user\n"
                + "\n<|im_end|>\n"
                + "<|im_start|>assistant\n<think>\n\n</think>\n"
            )
        else:
            fixed_prompt = (
                "<|im_start|>system\n"
                + system_prompt + "\n"
                + "<|im_end|>\n"
                + "<|im_start|>user\n"
                + "\n<|im_end|>\n"
                + "<|im_start|>assistant\n"
            )
    fixed_tokens = len(tokenizer.encode(fixed_prompt))
    max_input_tokens = max_model_tokens - reserved_tokens - fixed_tokens
    input_tokens = tokenizer.encode(input_text)
    if len(input_tokens) > max_input_tokens:
        input_tokens = input_tokens[:max_input_tokens]
    truncated_input = tokenizer.decode(input_tokens)
    if reasoning_model:
        prompt = truncated_input 
    else:
        prompt = truncated_input
    if think_mode:
        completion_prompt = (
            "<|im_start|>system\n"
            + system_prompt #+ "\n"
            + "<|im_end|>\n"
            + "<|im_start|>user\n"
            + prompt #+ "\n"
            + "<|im_end|>\n"
            + "<|im_start|>assistant\n"
        )
    else:
        if reasoning_model:
            completion_prompt = (
                "<|im_start|>system\n"
                + system_prompt #+ "\n"
                + "<|im_end|>\n"
                + "<|im_start|>user\n"
                + prompt #+ "\n"
                + "<|im_end|>\n"
                + "<|im_start|>assistant\n<think>\n\n</think>\n"
            )
        else:
            completion_prompt = (
                "<|im_start|>system\n"
                + system_prompt #+ "\n"
                + "<|im_end|>\n"
                + "<|im_start|>user\n"
                + prompt #+ "\n"
                + "<|im_end|>\n"
                + "<|im_start|>assistant\n"
            )
    return completion_prompt, len(tokenizer.encode(completion_prompt))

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
    max_try_retry = 1 if debug else 1
    max_tokens = max_model_tokens
    max_new_tokens = max_new_tokens_init

    def _fill_fail(_item, resp_text='error'):
        _item['predicted_label_max'] = 'error'
        _item['predicted_label_avg'] = 0.5
        _item['predicted_yesno'] = 'error'
        _item['predicted_yesno_score'] = 0.5
        # 关键：将传入的 resp_text 写入 response 字段
        _item['response'] = resp_text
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
            
            # 解析结果，注意这里会返回 (None, None, final_text) 如果解析失败
            tmp_res = get_next_token_probs(response_chunks, tokenizer, think_mode=think_mode, debug=debug)
            
            # 解包返回值
            label_logits_result, yesno_logits_result, response_text = tmp_res

            # 判断是否解析成功
            if yesno_logits_result is None:
                # === 解析失败 (没找到 Answer: yes/no) ===
                if attempt < max_try_retry and not debug:
                    # 如果还有重试机会，继续重试
                    continue
                else:
                    # 重试耗尽，或者在 debug 模式下
                    # 关键修改：调用 _fill_fail 时，把已经生成的 response_text (包含 think) 传进去
                    _fill_fail(item, resp_text=response_text)
            else:
                # === 解析成功 ===
                if debug:
                    pred_yesno = max(yesno_logits_result, key=yesno_logits_result.get)
                    item['predicted_yesno'] = pred_yesno
                    item['predicted_yesno_score'] = yesno_logits_result.get('yes', 0.0)
                    item['response'] = response_text
                    print(f"[DEBUG][score {attempt}] response:\n", pred_yesno, yesno_logits_result.get('yes', 0.0))
                    print(f"[DEBUG][attempt {attempt}] response:\n", response_text)
                    break

                item['predicted_label_max'] = 'error'
                item['predicted_label_avg'] = 0.5

                pred_yesno = max(yesno_logits_result, key=yesno_logits_result.get)
                item['predicted_yesno'] = pred_yesno
                item['predicted_yesno_score'] = yesno_logits_result.get('yes', 0.0)
                item['response'] = response_text

            # 统一写入文件（无论是成功解析，还是失败但保留了think）
            if not debug:
                with open(file_path, "a+", encoding="utf8") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f.flush()
            break

        except Exception as e:
            msg = str(e)
            # 上下文超限：增大 reserved tokens 再试
            if 'InvalidRequestError' in msg and 'maximum context' in msg:
                max_new_tokens += 1024
                if attempt < max_try_retry:
                    continue
                else:
                    _fill_fail(item, resp_text=f'error: {msg}')
                    if not debug:
                        with open(file_path, "a+", encoding="utf8") as f:
                            f.write(json.dumps(item, ensure_ascii=False) + "\n")
                            f.flush()
                    break
            # JSON 解码这类可重试错误
            elif 'JSONDecodeError' in msg:
                if attempt < max_try_retry:
                    continue
                else:
                    _fill_fail(item, resp_text=f'error: {msg}')
                    if not debug:
                        with open(file_path, "a+", encoding="utf8") as f:
                            f.write(json.dumps(item, ensure_ascii=False) + "\n")
                            f.flush()
                    break
            else:
                traceback.print_exc()
                _fill_fail(item, resp_text=f'error: {msg}')
                if not debug:
                    with open(file_path, "a+", encoding="utf8") as f:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        f.flush()
                break

def list_jsonl_files(dir_path):
    p = Path(dir_path)
    return [str(f.resolve()) for f in p.glob("*.jsonl")]

def main():
    args = parse_args()
    # 解析模型名和类型
    model_short_name = get_model_short_name(args.model_name)
    model_type = get_model_type(args.model_name)
    # 解析输入数据集名
    input_dir_last = os.path.basename(os.path.normpath(args.input_dir))
    # 结果目录
    result_dir = os.path.join(args.result_dir, input_dir_last, model_type)
    think_type = 'think' if args.think_mode else 'no_think'
    os.makedirs(os.path.join(result_dir, think_type), exist_ok=True)
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    # 获取max_model_tokens
    max_model_tokens = get_max_model_tokens(args.model_name)
    # openai client
    openai.api_key = args.api_key
    openai.api_base = args.api_base
    print(args.model_name)
    print(args.api_base)
    client = OpenAI(api_key=args.api_key, base_url=args.api_base)
    system_prompt = 'You are a helpful assistant.'
    system_prompt = ''
    jsonl_list = list_jsonl_files(args.input_dir)
    for input_file_name in jsonl_list:
        with open(input_file_name, 'r', encoding='utf-8') as f:
            line_count = sum(1 for _ in f)
        base_name = os.path.basename(input_file_name)
        dataset_name = os.path.splitext(base_name)[0].split('.')[0]
        with open(input_file_name, 'r', encoding='utf-8') as f:
            L = f.readlines()
        input_data = [json.loads(i) for i in L]
        task_type = input_data[0]['task_type']
        predict_way = input_data[0]['predict_way']
        file_path = os.path.join(result_dir, think_type, f"{dataset_name}.{model_short_name}_{task_type}_{think_type}.jsonl")
        if not os.path.exists(file_path):
            with open(file_path, 'w') as f:
                pass
        with open(file_path, 'r', encoding='utf-8') as f:
            L = f.readlines()
        if len(L) > 0:
            finish_id = {str(json.loads(i)['qid']) + '#' + str(json.loads(i)['docid']) for i in L}
        else:
            finish_id = set()
        input_list = [i for i in input_data if str(i['qid']) + '#' + str(i['docid']) not in finish_id]
        print(dataset_name)
        print(len(input_list))
        print('***************')
        if len(input_list) == 0:
            continue
        if args.debug:
            print(args)
            deal(input_list[0], model_short_name, file_path, tokenizer, system_prompt, client,
                max_model_tokens, args.max_new_tokens_init, args.temperature, args.think_mode, args.reasoning_model, args.debug)
            break
        else:
            with tqdm_joblib(desc="My calculation", total=len(input_list)):
                Parallel(n_jobs=args.workers, prefer="threads")(
                    [delayed(deal)(
                        x, model_short_name, file_path, tokenizer, system_prompt, client,
                        max_model_tokens, args.max_new_tokens_init, args.temperature, args.think_mode, args.reasoning_model, args.debug
                    ) for x in input_list]
                )

if __name__ == "__main__":
    main()