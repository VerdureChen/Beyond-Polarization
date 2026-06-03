import os
import json
import re

def extract_think_content(response_text):
    """
    从 response 字段中提取 [思考中] 内容（包含标签）。
    """
    if not response_text:
        return ""
    # 使用非贪婪匹配提取 <think> 内容
    match = re.search(r'(<think>.*?</think>)', response_text, re.DOTALL)
    if match:
        return match.group(1)
    return ""

def process_dataset(source_file, target_file, output_file):
    print(f"Processing:\n Source: {source_file}\n Target: {target_file}\n Output: {output_file}")
    
    # 1. 读取源文件，建立 (qid, docid) -> think_content 的映射
    think_map = {}
    try:
        with open(source_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    qid = str(data.get('qid', ''))
                    docid = str(data.get('docid', ''))
                    response = data.get('response', '')
                    
                    think_content = extract_think_content(response)
                    if think_content:
                        think_map[(qid, docid)] = think_content
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        print(f"Error: Source file not found: {source_file}")
        return

    print(f"Loaded {len(think_map)} think entries from source.")

    # 2. 读取目标文件，追加 think 内容，并写入输出文件
    matched_count = 0
    try:
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(target_file, 'r', encoding='utf-8') as f_in, \
             open(output_file, 'w', encoding='utf-8') as f_out:
            
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    qid = str(data.get('qid', ''))
                    docid = str(data.get('docid', ''))
                    
                    key = (qid, docid)
                    if key in think_map:
                        think_content = think_map[key]
                        # 追加到 input 字段后面，添加换行符
                        if 'input' in data:
                            data['input'] = data['input'] + think_content
                            matched_count += 1
                    
                    f_out.write(json.dumps(data, ensure_ascii=False) + "\n")
                except json.JSONDecodeError:
                    continue
                    
    except FileNotFoundError:
        print(f"Error: Target file not found: {target_file}")
        return

    print(f"Finished. Matched and updated {matched_count} entries.\n")

def main():
    # 路径配置
    source_base_dir = "${EVAL_DIR}/main_result_tf/qwen3-8b-sft-thinkonly"
    target_base_dir = "${EVAL_DIR}/input"
    
    # 输出目录：这里设置为一个新的目录，避免直接覆盖。确认无误后可手动替换或修改此处路径。
    output_base_dir = "${EVAL_DIR}/input_with_think_8B"

    # 遍历源目录寻找 .jsonl 文件
    for root, dirs, files in os.walk(source_base_dir):
        for file in files:
            if file.endswith(".sft-thinkonly_pointwise_think.jsonl"):
                source_path = os.path.join(root, file)
                
                # 解析路径结构，推断对应的目标文件路径
                # 源路径结构示例: .../tf_think_BRIGHT_yesno_only/sft-thinkonly/think/stackoverflow.sft-thinkonly_pointwise_think.jsonl
                rel_path = os.path.relpath(root, source_base_dir)
                path_parts = rel_path.split(os.sep)
                
                # 提取子目录名 (如 tf_think_BRIGHT_yesno_only)
                if len(path_parts) > 0:
                    subdir = path_parts[0]
                else:
                    print(f"Skipping {source_path}: Cannot determine subdir")
                    continue

                # 提取数据集名称 (如 stackoverflow)
                dataset_name = file.replace(".sft-thinkonly_pointwise_think.jsonl", "")
                target_filename = f"{dataset_name}.yesno_only.jsonl"
                
                # 构建目标文件路径
                target_path = os.path.join(target_base_dir, subdir, target_filename)
                
                # 构建输出文件路径
                output_path = os.path.join(output_base_dir, subdir, target_filename)
                
                if os.path.exists(target_path):
                    process_dataset(source_path, target_path, output_path)
                else:
                    print(f"Skipping {source_path}: Target file not found at {target_path}")

if __name__ == "__main__":
    main()