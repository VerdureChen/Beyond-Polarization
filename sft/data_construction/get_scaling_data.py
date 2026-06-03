import json
import os
import random
import re

# ================= 配置区域 =================
# 输入文件路径
INPUT_FILE = "${DATA_DIR}/new_train_think.json"

# 抽样数量列表 (1w, 3w, 5w, 7w, 9w)
SAMPLE_SIZES = [10000, 100000, 200000]

# 输出目录
OUTPUT_DIR = os.path.join("${DATA_DIR}", "scaling_datasets")
# ===========================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def make_empty_think(text):
    """
    将 <think>...</think> 及其内容替换为 <think>\n\n</think>
    保留后续的 Answer 部分
    """
    # 匹配 <think> 开始，到 </think> 结束的所有内容
    pattern = r"<think>.*?</think>"
    # 替换为指定的空标签格式
    replacement = "<think>\n\n</think>"
    
    # re.DOTALL 让 . 可以匹配换行符
    new_text = re.sub(pattern, replacement, text, flags=re.DOTALL)
    return new_text

def main():
    print(f"正在加载数据: {INPUT_FILE} ...")
    
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"读取文件出错: {e}")
        return

    total_count = len(data)
    print(f"原始数据总量: {total_count}")

    ensure_dir(OUTPUT_DIR)

    # 随机打乱 (固定种子以便复现)
    random.seed(42)
    random.shuffle(data)

    for size in SAMPLE_SIZES:
        if size > total_count:
            print(f"警告: 请求数量 {size} 超过总数，跳过。")
            continue

        print(f"\n正在处理 {int(size/10000)}w 数据集...")

        # 切片 (2w 是 4w 的子集)
        current_sample = data[:size]
        suffix = f"{int(size/1000)}k"

        # 1. 生成带完整 Think 的文件
        file_with_think = os.path.join(OUTPUT_DIR, f"ds_train_{suffix}_with_think.json")
        with open(file_with_think, 'w', encoding='utf-8') as f:
            json.dump(current_sample, f, ensure_ascii=False, indent=2)
        print(f"  -> [With Think] 已生成: {os.path.basename(file_with_think)}")

        # 2. 生成空 Think 的文件 (nothink)
        # 格式变为: <think>\n\n</think> \nAnswer: true
        data_nothink = []
        for item in current_sample:
            new_item = item.copy()
            new_item['output'] = make_empty_think(item['output'])
            data_nothink.append(new_item)

        file_nothink = os.path.join(OUTPUT_DIR, f"ds_train_{suffix}_nothink.json")
        with open(file_nothink, 'w', encoding='utf-8') as f:
            json.dump(data_nothink, f, ensure_ascii=False, indent=2)
        print(f"  -> [No Think]   已生成: {os.path.basename(file_nothink)}")

    print(f"\n全部完成！输出路径: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()