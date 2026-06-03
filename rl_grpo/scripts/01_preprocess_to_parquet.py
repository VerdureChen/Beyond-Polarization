#!/usr/bin/env python3
import re, json, os, argparse
from typing import Any, List, Dict, Optional

from tqdm import tqdm
import datasets  # pip install datasets

ANSWER_RE = re.compile(r"(?im)^\s*Answer:\s*(true|false)\s*$")


def extract_label(output: str) -> Optional[str]:
    """Parse 'Answer: true/false' from model output."""
    m = ANSWER_RE.search(output or "")
    return m.group(1).lower() if m else None


def load_records(json_path: str) -> List[Dict[str, Any]]:
    """
    支持两种常见 JSON 结构：
    1) 顶层是 list: [ {...}, {...} ]
    2) 顶层是 dict，包含 data/items/records/examples 字段: {"data":[...]} / {"items":[...]}
    """
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("data", "items", "records", "examples"):
            if k in obj and isinstance(obj[k], list):
                return obj[k]
        raise ValueError(
            f"JSON 顶层是 dict，但未找到 list 字段（data/items/records/examples）：{list(obj.keys())}"
        )
    raise ValueError(f"不支持的 JSON 顶层类型：{type(obj)}")


def build_messages(instruction: str, inp: str, instruction_role: str) -> List[Dict[str, str]]:
    """
    将 instruction/input 转为 HF chat_template messages 格式：
      - instruction_role=system: system=instruction, user=input
      - instruction_role=user: user=instruction + '\n\n' + input
    """
    instruction = (instruction or "").strip()
    inp = (inp or "").strip()

    if instruction_role == "system":
        msgs: List[Dict[str, str]] = []
        if instruction:
            msgs.append({"role": "system", "content": instruction})
        # user 内容为空会让某些模板不稳定，尽量保证有 user
        user_content = inp if inp else " "
        msgs.append({"role": "user", "content": user_content})
        return msgs

    # instruction_role == "user"
    combined = instruction + ("\n\n" + inp if inp else "")
    combined = combined.strip() if combined.strip() else " "
    return [{"role": "user", "content": combined}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_in", required=True, help="输入 JSON 文件（顶层为 list 或 dict->list）")
    ap.add_argument("--parquet_out", required=True, help="输出 Parquet 文件前缀（自动加 _train/_val.parquet）")

    ap.add_argument("--data_source", default="ranking_binary", help="data_source 字段")
    ap.add_argument("--ability", default="ranking", help="ability 字段（任务类别）")

    ap.add_argument(
        "--instruction_role",
        choices=["system", "user"],
        default="user",
        help="instruction 放到 system 还是拼到 user",
    )

    ap.add_argument("--skip_if_no_answer", action="store_true", help="output 没有 Answer 行就跳过")
    ap.add_argument("--train_ratio", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--print_schema", action="store_true", help="写出后打印 features/schema 和一条样例")
    args = ap.parse_args()

    records = load_records(args.json_in)

    rows: List[Dict[str, Any]] = []
    print("Processing records -> verl parquet rows ...")
    for idx, obj in enumerate(tqdm(records)):
        instr = (obj.get("instruction") or "").strip()
        inp = (obj.get("input") or "").strip()
        out = (obj.get("output") or "").strip()

        label = extract_label(out)
        if label is None and args.skip_if_no_answer:
            continue

        messages = build_messages(instr, inp, instruction_role=args.instruction_role)

        # verl 推荐 5 字段
        row = {
            "data_source": args.data_source,
            "prompt": messages,  # <-- 关键：messages list，而不是拼成一个字符串
            "ability": args.ability,
            "reward_model": {
                "style": "rule",
                # 建议存 bare label（true/false）；你的 reward_fn 自己决定如何比对
                "ground_truth": (label or ""),
            },
            "extra_info": {
                "index": idx,
                # split 会在切分后再补上
            },
        }
        rows.append(row)

    if not rows:
        print("Warning: No valid rows produced. Check your regex / input JSON.")
        return

    ds = datasets.Dataset.from_list(rows).shuffle(seed=args.seed)

    test_size = max(0.0, min(1.0, 1.0 - float(args.train_ratio)))
    split = ds.train_test_split(test_size=test_size, seed=args.seed)

    def add_split(example, split_name: str):
        ei = dict(example.get("extra_info") or {})
        ei["split"] = split_name
        example["extra_info"] = ei
        return example

    train_ds = split["train"].map(lambda ex: add_split(ex, "train"))
    val_ds = split["test"].map(lambda ex: add_split(ex, "val"))

    base, ext = os.path.splitext(args.parquet_out)
    if ext.lower() == ".parquet":
        base = base  # 用户传了完整文件名，也当作前缀
    out_train = f"{base}_train.parquet"
    out_val = f"{base}_val.parquet"

    os.makedirs(os.path.dirname(os.path.abspath(out_train)), exist_ok=True)

    train_ds.to_parquet(out_train)
    val_ds.to_parquet(out_val)

    print(f"\n[Done] total={len(ds)}  train={len(train_ds)}  val={len(val_ds)}")
    print(f"  - {out_train}")
    print(f"  - {out_val}")

    if args.print_schema:
        print("\n[Train features/schema]")
        print(train_ds.features)
        print("\n[One example]")
        print(json.dumps(train_ds[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
