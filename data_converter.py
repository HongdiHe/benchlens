"""
数据转换模块
将PDF提取的问答对转换为采样输入格式
"""

import json
import os
from typing import List, Dict, Any
from pathlib import Path


def convert_qa_to_sample_format(
    qa_file: str,
    output_file: str,
    question_field: str = "question",
    answer_field: str = "answer"
) -> int:
    """
    将问答对JSON转换为采样输入格式（JSONL）

    Args:
        qa_file: 问答对JSON文件路径
        output_file: 输出JSONL文件路径
        question_field: 问题字段名
        answer_field: 答案字段名

    Returns:
        转换的问题数量
    """
    # 读取问答对
    with open(qa_file, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)

    # 确保输出目录存在
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in qa_data:
            # 跳过解析失败或空结果的条目
            if item.get("parse_failed") or item.get("no_qa_pairs"):
                continue

            # 获取问题和答案
            question = item.get(question_field, "")
            answer = item.get(answer_field, "")

            if not question:
                continue

            # 构建采样格式
            sample = {
                "prompt": [{"role": "user", "content": question}],
                "label": answer,
                "metadata": {
                    "source_pdf": item.get("source_pdf", ""),
                    "category": item.get("category", ""),
                    "id": item.get("id", ""),
                }
            }

            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
            count += 1

    return count


def convert_sample_to_dataset_format(
    sample_file: str,
    output_file: str
) -> int:
    """
    将采样输入格式转换为数据集格式（用于统计）

    Args:
        sample_file: 采样输入JSONL文件
        output_file: 输出数据集JSON文件

    Returns:
        转换的问题数量
    """
    dataset = []

    with open(sample_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            item = json.loads(line)
            prompt = item.get("prompt", [])

            if prompt and len(prompt) > 0:
                question = prompt[0].get("content", "")
            else:
                question = ""

            metadata = item.get("metadata", {})

            dataset_item = {
                "题目": question,
                "标准答案": item.get("label", ""),
                "学科类别": metadata.get("category", "Unknown"),
                "source_pdf": metadata.get("source_pdf", ""),
                "id": metadata.get("id", ""),
            }
            dataset.append(dataset_item)

    # 确保输出目录存在
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    return len(dataset)


if __name__ == "__main__":
    # 测试转换
    import argparse

    parser = argparse.ArgumentParser(description="数据格式转换工具")
    parser.add_argument("--input", type=str, required=True, help="输入文件")
    parser.add_argument("--output", type=str, required=True, help="输出文件")
    parser.add_argument("--mode", type=str, choices=["qa_to_sample", "sample_to_dataset"],
                       default="qa_to_sample", help="转换模式")

    args = parser.parse_args()

    if args.mode == "qa_to_sample":
        count = convert_qa_to_sample_format(args.input, args.output)
        print(f"已转换 {count} 个问题到采样格式")
    else:
        count = convert_sample_to_dataset_format(args.input, args.output)
        print(f"已转换 {count} 个问题到数据集格式")
