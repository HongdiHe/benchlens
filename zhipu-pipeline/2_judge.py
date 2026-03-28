#!/usr/bin/env python3
"""
多并发评判脚本
从 sampled_output.jsonl 读取数据，对每个响应进行评判，边评判边存储
"""

import json
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple, Optional
import time
import hashlib
import asyncio
from openai_sampler import OpenAISampler
import re


class ConcurrentJudge:
    def __init__(
        self, 
        num_workers: int = 10, 
        output_file: str = "judged_output.jsonl",
        judge_model: str = "deepseek-v3-0324",
        judge_api_key: Optional[str] = None,
        judge_base_url: Optional[str] = None,
    ):
        """
        初始化并发评判器
        
        Args:
            num_workers: 并发线程数
            output_file: 输出文件路径
            judge_model: 评判模型名称
            judge_api_key: 评判 API key
            judge_base_url: 评判 API base URL
        """
        self.num_workers = num_workers
        self.output_file = output_file
        self.file_lock = threading.Lock()
        
        # 初始化评判器
        self.judge = OpenAISampler(
            api_key=judge_api_key,
            base_url=judge_base_url,
            model=judge_model,
            temperature=0.0,
            max_tokens=16384,
        )
        
        # 确保输出目录存在
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
    def load_input_data(self, input_file: str) -> List[Dict[str, Any]]:
        """加载输入数据"""
        data = []
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
    
    def get_record_id(self, record: Dict[str, Any]) -> str:
        """计算记录的唯一标识"""
        prompt_hash = record.get("prompt_hash", "")
        sample_idx = record.get("sample_idx", 0)
        return f"{prompt_hash}_{sample_idx}"
    
    def load_completed_judges(self) -> Set[str]:
        """
        加载已完成的评判记录
        
        Returns:
            Set[record_id]: 已完成的记录 ID 集合
        """
        completed = set()
        if not Path(self.output_file).exists():
            return completed
        
        try:
            with open(self.output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        result = json.loads(line)
                        record_id = result.get("record_id")
                        if record_id:
                            completed.add(record_id)
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"警告: 加载已完成评判时出错: {e}")
        
        return completed
    
    def build_judge_prompt(self, record: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        构建评判 prompt
        
        Args:
            record: 包含 prompt, response, label 的记录
            
        Returns:
            评判消息列表
        """
        prompt = record.get("prompt", [])
        response = record.get("response", "")
        label = record.get("label", "")
        
        # 提取原始问题
        if prompt and isinstance(prompt, list) and len(prompt) > 0:
            original_question = prompt[0].get("content", "")
        else:
            original_question = ""
        
        judge_prompt = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {original_question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available.""".format(original_question=original_question, correct_answer=label, response=response)

        return [{"role": "user", "content": judge_prompt}]
    
    def judge_one(self, record: Dict[str, Any], record_idx: int) -> Optional[Dict[str, Any]]:
        """
        对单条记录进行评判
        
        Args:
            record: 输入记录
            record_idx: 记录索引（用于日志）
            
        Returns:
            评判结果字典
        """
        record_id = self.get_record_id(record)
        
        try:
            # 构建评判 prompt
            judge_messages = self.build_judge_prompt(record)
            
            # 调用评判模型
            judge_output, judge_details = asyncio.run(
                self.judge.get_resp(judge_messages)
            )
            
            # 解析评判结果
            CORRECTNESS_PATTERN = r"(?i)\*{0,2}correct\*{0,2}\s*:\s*(no|yes)"
            EXTRACTED_PATTERN = r"(?i)\*{0,2}extracted_final_answer\*{0,2}\s*:\s*(.+)"
            match = re.search(CORRECTNESS_PATTERN, judge_output, flags=re.IGNORECASE)
            correctness = match.group(1) if match else None
            match = re.search(EXTRACTED_PATTERN, judge_output, flags=re.IGNORECASE)
            extracted_final_answer = match.group(1) if match else None
            if correctness and extracted_final_answer:
                    correctness = correctness.lower()
            is_correct = 1.0 if correctness == "yes" else 0
            
            result = {
                "record_id": record_id,
                "record_idx": record_idx,
                "prompt": record.get("prompt"),
                "prompt_hash": record.get("prompt_hash"),
                "prompt_idx": record.get("prompt_idx"),
                "sample_idx": record.get("sample_idx"),
                "response": record.get("response"),
                "label": record.get("label"),
                "judge_output": judge_output,
                "is_correct": is_correct,
                "extracted_final_answer": extracted_final_answer,
                "judge_details": judge_details,
                "original_details": record.get("details", {}),
                "metadata": record.get("metadata", {})
            }
            return result
        except Exception as e:
            print(f"评判失败 (record_idx={record_idx}): {e}")
            return None
    
    def write_result(self, result: Dict[str, Any]):
        """线程安全地写入结果到文件"""
        if result is None:
            return
            
        with self.file_lock:
            with open(self.output_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                f.flush()  # 立即刷新，确保数据写入磁盘
    
    def run(self, input_file: str, resume: bool = True):
        """
        运行评判任务 - 全局并发评判所有任务
        
        Args:
            input_file: 输入文件路径
            resume: 是否启用续采功能（默认: True）
        """
        print(f"加载输入文件: {input_file}")
        data = self.load_input_data(input_file)
        print(f"共加载 {len(data)} 条记录")
        
        # 加载已完成的评判统计
        completed_judges = set()
        if resume:
            print(f"检查已完成的评判...")
            completed_judges = self.load_completed_judges()
            if completed_judges:
                print(f"发现 {len(completed_judges)} 条已完成评判")
            else:
                print("未发现已完成评判，将从头开始")
        else:
            # 如果不续采，清空输出文件
            with open(self.output_file, 'w', encoding='utf-8') as f:
                pass
            print("续采功能已禁用，将从头开始评判")
        
        # 收集所有需要评判的任务
        tasks = []
        for record_idx, record in enumerate(data):
            record_id = self.get_record_id(record)
            if record_id not in completed_judges:
                tasks.append((record_idx, record))
        
        total_tasks = len(data)
        already_completed = total_tasks - len(tasks)
        
        if not tasks:
            print(f"所有任务已完成！共 {total_tasks} 条记录")
            return
        
        print(f"开始全局并发评判")
        print(f"  总任务数: {total_tasks} 条")
        print(f"  已完成: {already_completed} 条")
        print(f"  待评判: {len(tasks)} 条")
        print(f"  输出文件: {self.output_file}")
        print(f"  并发线程数: {self.num_workers}")
        print(f"  续采功能: {'启用' if resume else '禁用'}")
        print("-" * 50)
        
        total_start_time = time.time()
        completed_count = 0
        failed_count = 0
        
        # 使用全局线程池并发执行所有任务
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            # 提交所有任务
            future_to_task = {}
            for record_idx, record in tasks:
                future = executor.submit(self.judge_one, record, record_idx)
                future_to_task[future] = record_idx
            
            # 处理完成的任务
            for future in as_completed(future_to_task):
                record_idx = future_to_task[future]
                try:
                    result = future.result()
                    if result:
                        self.write_result(result)
                        completed_count += 1
                        
                        # 每完成一定数量显示进度
                        if completed_count % 10 == 0 or completed_count == len(tasks):
                            total_done = already_completed + completed_count
                            progress = (total_done / total_tasks) * 100
                            elapsed = time.time() - total_start_time
                            speed = completed_count / elapsed if elapsed > 0 else 0
                            remaining = len(tasks) - completed_count
                            eta = remaining / speed if speed > 0 else 0
                            print(f"进度: {total_done}/{total_tasks} ({progress:.1f}%) | "
                                  f"本次新增: {completed_count}/{len(tasks)} | "
                                  f"速度: {speed:.2f} 条/秒 | "
                                  f"预计剩余: {eta:.0f} 秒")
                    else:
                        failed_count += 1
                except Exception as e:
                    failed_count += 1
                    print(f"任务执行异常 (record_idx={record_idx}): {e}")
        
        total_elapsed = time.time() - total_start_time
        total_done = already_completed + completed_count
        
        print("-" * 50)
        print(f"全部完成！")
        print(f"  总任务数: {total_tasks} 条")
        print(f"  已完成: {total_done} 条 (本次新增 {completed_count} 条)")
        print(f"  失败: {failed_count} 条")
        print(f"  总耗时: {total_elapsed:.2f} 秒")
        if completed_count > 0:
            print(f"  平均速度: {completed_count / total_elapsed:.2f} 条/秒")
        print(f"结果已保存到: {self.output_file}")


def main():
    parser = argparse.ArgumentParser(description="多并发评判脚本")
    parser.add_argument(
        "--input_file",
        type=str,
        default="data/sampled_output.jsonl",
        help="输入文件路径 (默认: data/sampled_output.jsonl)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="data/judged_output.jsonl",
        help="输出文件路径 (默认: data/judged_output.jsonl)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=50,
        help="并发线程数 (默认: 10)"
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-5-mini-2025-08-07",
        help="评判模型名称"
    )
    parser.add_argument(
        "--judge_api_key",
        type=str,
        default="",
        help="评判 API key"
    )
    parser.add_argument(
        "--judge_base_url",
        type=str,
        default="",
        help="评判 API base URL"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="启用中断续采功能 (默认: 启用)"
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="禁用中断续采功能，从头开始评判"
    )
    
    args = parser.parse_args()
    
    judge = ConcurrentJudge(
        num_workers=args.num_workers,
        output_file=args.output_file,
        judge_model=args.judge_model,
        judge_api_key=args.judge_api_key,
        judge_base_url=args.judge_base_url,
    )
    
    judge.run(
        input_file=args.input_file,
        resume=args.resume
)


if __name__ == "__main__":
    main()

