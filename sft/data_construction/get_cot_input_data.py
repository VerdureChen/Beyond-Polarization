import json
import re
import os

def process_json_data(input_path, output_path):
    # 检查文件是否存在
    if not os.path.exists(input_path):
        print(f"错误: 找不到文件 {input_path}")
        return

    try:
        # 读取 JSON 文件
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 编译正则表达式，匹配 <think> 到 </think> 之间的所有内容（包括换行符）
        # re.DOTALL 模式让 . 可以匹配换行符
        think_pattern = re.compile(r'(<think>.*?</think>)', re.DOTALL)
        
        count = 0
        for item in data:
            if 'output' in item and 'input' in item:
                output_content = item['output']
                
                # 搜索匹配项
                match = think_pattern.search(output_content)
                
                if match:
                    think_block = match.group(1) # 获取包含标签的完整内容
                    
                    # 1. 将 <think> 内容追加到 input 字段后
                    # 这里加了一个换行符 \n 以保持格式整洁，如果不需要可以去掉
                    item['input'] = item['input'] + think_block
                    
                    # 2. 从 output 字段中移除 <think> 内容
                    # 使用 strip() 去除移除后可能残留的首尾空白字符
                    new_output = output_content.replace(think_block, '').strip()
                    item['output'] = new_output
                    
                    count += 1
        
        # 保存新的 JSON 文件
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            
        print(f"处理完成！共修改了 {count} 条数据。")
        print(f"新文件已保存至: {output_path}")

    except Exception as e:
        print(f"发生错误: {e}")

# 定义文件路径
source_file = '${DATA_DIR}/new_train_think.json'
# 定义输出文件路径 (为了安全起见，建议保存为新文件名，确认无误后再覆盖)
target_file = '${DATA_DIR}/new_train_think_input.json'

# 执行处理
if __name__ == "__main__":
    process_json_data(source_file, target_file)