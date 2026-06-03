import json
import random
from collections import defaultdict

def advanced_merge_with_custom_ratios(file_configs, output_path):
    """
    高级融合功能，支持更复杂的比例配置
    
    Args:
        file_configs: 文件配置列表，格式为[(文件路径, 目标数量或比例), ...]
        output_path: 输出文件路径
    """
    
    all_data = []
    file_data_map = {}
    
    # 读取数据
    for config in file_configs:
        file_path = config[0]
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                file_data_map[file_path] = data
                print(f"✓ 读取 {file_path}: {len(data)} 条数据")
                
        except Exception as e:
            print(f"✗ 读取 {file_path} 失败: {e}")
            file_data_map[file_path] = []
    
    # 计算采样策略
    sampled_data = []
    
    for config in file_configs:
        file_path, ratio_config = config[0], config[1]
        data = file_data_map[file_path]
        
        if isinstance(ratio_config, int):
            # 固定数量采样
            target_count = min(ratio_config, len(data))
            sampled = random.sample(data, target_count) if len(data) > target_count else data
        elif isinstance(ratio_config, float):
            # 比例采样
            target_count = int(len(data) * ratio_config)
            sampled = random.sample(data, target_count) if len(data) > target_count else data
        else:
            # 使用所有数据
            sampled = data
        
        # 添加来源标记
        for item in sampled:
            item['_source_file'] = file_path.split('/')[-1]
        
        sampled_data.extend(sampled)
        print(f"📊 {file_path}: 采样 {len(sampled)} 条数据")
    
    # 打乱并保存
    random.shuffle(sampled_data)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sampled_data, f, ensure_ascii=False, indent=2)
    
    # 输出统计信息
    print(f"\n🎉 融合完成！总数据量: {len(sampled_data)} 条")
    print(f"📁 输出文件: {output_path}")
    
    stats = defaultdict(int)
    for item in sampled_data:
        stats[item['_source_file']] += 1
    
    print("\n📈 数据分布统计:")
    for source, count in stats.items():
        percentage = count / len(sampled_data) * 100
        print(f"  {source}: {count} 条 ({percentage:.1f}%)")

# 使用示例 - 更灵活的比例配置
if __name__ == "__main__":
    configs = [
        ("${DATA_DIR}/new_train_think_gemini_1w.json", 10000),  # 固定取10000条
        ("${DATA_DIR}/new_train_think_gemini_10w.json", 10000),   # 取50%的数据
        ("${DATA_DIR}/new_train_think_gemini_30w_more.json", 10000),  # 取全部数据
        ("${DATA_DIR}/new_train_think.json", 20000),              # 取全部数据
        ("${DATA_DIR}/new_train_nothink.json", 20000)             # 取30%的数据
    ]
    
    output_file = "${DATA_DIR}/merged_custom_ratio.json"
    advanced_merge_with_custom_ratios(configs, output_file)