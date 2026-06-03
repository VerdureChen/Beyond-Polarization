import re

# ================= 配置区域 =================
# 1. 思考块正则：强制要求以 <think> 开头，中间有内容，以 </think> 结尾
#    (?s) 开启 dotall 模式，让 . 可以匹配换行符
THINK_BLOCK_RE = re.compile(r"(?s)^\s*<think>\s*(.*?)\s*</think>\s*(.*)$")

# 2. 答案行正则：
#    (?im) 开启 ignorecase 和 multiline
#    \b 确保匹配 true/false 单词边界，避免匹配到 "true_value" 等
#    允许 Answer: 后有空格，允许结尾有标点符号
ANSWER_LINE_RE = re.compile(r"(?im)^\s*Answer:\s*(true|false)\b")

# 3. 权重设置
W_THINK_FORMAT  = 0.1  # 格式分：写了完整的思考过程
W_ANSWER_FORMAT = 0.1  # 格式分：写了规范的 Answer 行
W_ANSWER_MATCH  = 0.80  # 准确分：答案对不对

# 4. 最小思考长度（字符数）
#    防止模型输出 <think>...</think> 空内容骗分
MIN_THINK_LEN = 0 
# ===========================================

def _parse_gt(gt: str):
    """
    解析 Ground Truth。
    兼容格式：
    1. "Answer: true"
    2. "true"
    3. "True"
    """
    if not gt:
        return None
    # 直接在字符串中搜索独立的 true 或 false 单词
    m = re.search(r"\b(true|false)\b", gt, re.IGNORECASE)
    return m.group(1).lower() if m else None

def _score_one(solution_str: str, ground_truth: str) -> float:
    if not solution_str:
        return 0.0

    s = solution_str.strip()
    gt_label = _parse_gt(ground_truth)

    # 初始化分数
    think_ok = 0.0
    ans_fmt_ok = 0.0
    ans_match = 0.0

    # --- 步骤 1: 检查思考过程 (CoT) ---
    m = THINK_BLOCK_RE.match(s)
    
    if m:
        # 成功匹配到完整的 <think>...</think> 结构
        think_content = m.group(1).strip()
        tail = m.group(2)  # 思考块后面的内容（应该包含 Answer）

        # 进一步检查：思考内容是否太短？
        if len(think_content) >= MIN_THINK_LEN:
            think_ok = 1.0
        else:
            # 思考太短，视为无效思考，不给格式分
            think_ok = 0.0
    else:
        # 正则匹配失败。
        # 【关键防作弊逻辑】：检查是否属于“有开头没结尾”的残缺格式
        if "<think>" in s:
            # 发现了 <think> 标签，但正则没匹配上，说明缺少 </think> 或者不在开头
            # 这是一个严重的结构错误，直接判 0 分，逼迫模型学会闭合标签
            return 0.0
        
        # 如果完全没有 <think> 标签，我们允许它继续检查答案（但拿不到 think_ok 的分）
        # tail 就等于原字符串
        tail = s
        think_ok = 0.0

    # --- 步骤 2: 检查答案格式 ---
    # 注意：我们只在 tail (思考块之后) 中寻找答案，防止答案写在思考块里
    am = ANSWER_LINE_RE.search(tail)
    
    if am:
        ans_fmt_ok = 1.0
        pred = am.group(1).lower()
        
        # --- 步骤 3: 检查答案正确性 ---
        # 只有当 GT 有效且预测正确时才给分
        if gt_label is not None and pred == gt_label:
            ans_match = 1.0

    # 计算总分
    total_score = (W_THINK_FORMAT * think_ok) + \
                  (W_ANSWER_FORMAT * ans_fmt_ok) + \
                  (W_ANSWER_MATCH * ans_match)
    
    return float(total_score)

def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """
    Verl 框架调用的入口函数
    """
    # 处理 batch (列表) 输入的情况
    if isinstance(solution_str, (list, tuple)):
        return [_score_one(s, g) for s, g in zip(solution_str, ground_truth)]
    
    # 处理单个字符串输入的情况
    return _score_one(solution_str, ground_truth)