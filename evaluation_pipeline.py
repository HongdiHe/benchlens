"""
评测流程管理模块
整合采样、评判、统计功能
"""

import json
import os
import re
import threading
import time
import hashlib
import asyncio
from pathlib import Path
from typing import Dict, List, Any, Set, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from datetime import datetime

# 导入采样器
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'zhipu-pipeline'))
from zhipuai_sampler import ZhipuaiSampler
from openai_sampler import OpenAISampler


class EvaluationPipeline:
    """评测流程管理器"""

    def __init__(self) -> None:
        self.is_paused = False
        self.is_stopped = False

    def pause(self) -> None:
        self.is_paused = True

    def resume(self) -> None:
        self.is_paused = False

    def stop(self) -> None:
        self.is_stopped = True
        self.is_paused = False

    def reset(self) -> None:
        self.is_paused = False
        self.is_stopped = False

    # ==================== 采样功能 ====================

    def run_sampling(
        self,
        input_file: str,
        output_file: str,
        num_samples: int,
        num_workers: int,
        api_keys: List[str],
        temperature: float = 1.0,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """
        运行采样任务（使用智谱AI）

        Args:
            input_file: 输入JSONL文件
            output_file: 输出JSONL文件
            num_samples: 每个问题采样次数
            num_workers: 每个API key的并发线程数
            api_keys: 智谱 API key列表
            temperature: 采样温度
            progress_callback: 进度回调

        Returns:
            统计信息
        """
        self.reset()

        # 为每个API key创建一个采样器
        samplers = [
            ZhipuaiSampler(
                api_key=api_key,
                temperature=temperature,
            )
            for api_key in api_keys
        ]

        # 创建API key索引锁
        sampler_lock = threading.Lock()
        sampler_index = [0]  # 使用列表以便在闭包中修改

        def get_next_sampler():
            """轮询获取下一个采样器"""
            with sampler_lock:
                sampler = samplers[sampler_index[0]]
                sampler_index[0] = (sampler_index[0] + 1) % len(samplers)
                return sampler

        # 加载输入数据
        data = []
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))

        # 确保输出目录存在
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)

        # 加载已完成的采样
        completed_samples = self._load_completed_samples(output_file)

        # 收集任务
        tasks = []
        for prompt_idx, prompt_data in enumerate(data):
            prompt_hash = self._get_prompt_hash(prompt_data)
            completed_indices = completed_samples.get(prompt_hash, set())

            for sample_idx in range(num_samples):
                if sample_idx not in completed_indices:
                    tasks.append((prompt_idx, prompt_data, prompt_hash, sample_idx))

        total_tasks = len(data) * num_samples
        already_completed = total_tasks - len(tasks)

        if not tasks:
            return {
                "total": total_tasks,
                "completed": total_tasks,
                "failed": 0,
                "message": "所有采样任务已完成"
            }

        # 执行采样
        file_lock = threading.Lock()
        completed_count = 0
        failed_count = 0

        def sample_one(prompt_data, sample_idx, prompt_hash, prompt_idx):
            message_list = prompt_data["prompt"]
            try:
                # 获取一个采样器（轮询方式）
                sampler = get_next_sampler()
                # 智谱采样器是同步的
                output, output_details = sampler.get_resp(message_list)
                return {
                    "prompt": message_list,
                    "prompt_hash": prompt_hash,
                    "prompt_idx": prompt_idx,
                    "sample_idx": sample_idx,
                    "response": output,
                    "details": output_details,
                    "label": prompt_data.get("label", ""),
                    "metadata": prompt_data.get("metadata", {})
                }
            except Exception as e:
                print(f"采样失败 (prompt_idx={prompt_idx}, sample_idx={sample_idx}): {e}")
                return None

        # 总并发数 = API key数量 × 每个key的并发数
        total_workers = len(api_keys) * num_workers
        with ThreadPoolExecutor(max_workers=total_workers) as executor:
            future_to_task = {}
            for prompt_idx, prompt_data, prompt_hash, sample_idx in tasks:
                if self.is_stopped:
                    break
                future = executor.submit(sample_one, prompt_data, sample_idx, prompt_hash, prompt_idx)
                future_to_task[future] = (prompt_idx, sample_idx)

            for future in as_completed(future_to_task):
                if self.is_stopped:
                    break

                while self.is_paused:
                    time.sleep(0.5)
                    if self.is_stopped:
                        break

                prompt_idx, sample_idx = future_to_task[future]
                try:
                    result = future.result()
                    if result:
                        with file_lock:
                            with open(output_file, 'a', encoding='utf-8') as f:
                                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                        completed_count += 1
                    else:
                        failed_count += 1
                except Exception as e:
                    failed_count += 1
                    print(f"任务异常: {e}")

                if progress_callback:
                    progress_callback(already_completed + completed_count, total_tasks)

        return {
            "total": total_tasks,
            "completed": already_completed + completed_count,
            "failed": failed_count,
            "message": "采样完成" if not self.is_stopped else "采样已停止"
        }

    # ==================== 评判功能 ====================

    def run_judging(
        self,
        input_file: str,
        output_file: str,
        num_workers: int,
        api_keys: List[str],
        base_url: str,
        model: str,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """
        运行评判任务

        Args:
            input_file: 采样输出JSONL文件
            output_file: 评判输出JSONL文件
            num_workers: 每个API key的并发线程数
            api_keys: API key列表
            base_url: API base URL
            model: 评判模型名称
            progress_callback: 进度回调

        Returns:
            统计信息
        """
        self.reset()

        # 为每个API key创建一个评判器
        judges = [
            OpenAISampler(
                api_key=api_key,
                base_url=base_url,
                model=model,
                temperature=1.0,  # 某些模型只支持默认值1.0
            )
            for api_key in api_keys
        ]

        # 创建API key索引锁
        judge_lock = threading.Lock()
        judge_index = [0]  # 使用列表以便在闭包中修改

        def get_next_judge():
            """轮询获取下一个评判器"""
            with judge_lock:
                judge = judges[judge_index[0]]
                judge_index[0] = (judge_index[0] + 1) % len(judges)
                return judge

        # 加载输入数据
        data = []
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))

        # 确保输出目录存在
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)

        # 加载已完成的评判
        completed_judges = self._load_completed_judges(output_file)

        # 收集任务
        tasks = []
        for record_idx, record in enumerate(data):
            record_id = f"{record.get('prompt_hash', '')}_{record.get('sample_idx', 0)}"
            if record_id not in completed_judges:
                tasks.append((record_idx, record, record_id))

        total_tasks = len(data)
        already_completed = total_tasks - len(tasks)

        if not tasks:
            return {
                "total": total_tasks,
                "completed": total_tasks,
                "failed": 0,
                "message": "所有评判任务已完成"
            }

        # 执行评判
        file_lock = threading.Lock()
        completed_count = 0
        failed_count = 0

        def judge_one(record, record_idx, record_id):
            try:
                # 获取一个评判器（轮询方式）
                judge = get_next_judge()
                judge_messages = self._build_judge_prompt(record)
                judge_output, judge_details = asyncio.run(judge.get_resp(judge_messages))

                # 解析评判结果
                CORRECTNESS_PATTERN = r"(?i)\*{0,2}correct\*{0,2}\s*:\s*(no|yes)"
                EXTRACTED_PATTERN = r"(?i)\*{0,2}extracted_final_answer\*{0,2}\s*:\s*(.+)"

                match = re.search(CORRECTNESS_PATTERN, judge_output)
                correctness = match.group(1).lower() if match else None

                match = re.search(EXTRACTED_PATTERN, judge_output)
                extracted_answer = match.group(1) if match else None

                is_correct = 1.0 if correctness == "yes" else 0

                return {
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
                    "extracted_final_answer": extracted_answer,
                    "judge_details": judge_details,
                    "metadata": record.get("metadata", {})
                }
            except Exception as e:
                print(f"评判失败 (record_idx={record_idx}): {e}")
                return None

        # 总并发数 = API key数量 × 每个key的并发数
        total_workers = len(api_keys) * num_workers
        with ThreadPoolExecutor(max_workers=total_workers) as executor:
            future_to_task = {}
            for record_idx, record, record_id in tasks:
                if self.is_stopped:
                    break
                future = executor.submit(judge_one, record, record_idx, record_id)
                future_to_task[future] = record_idx

            for future in as_completed(future_to_task):
                if self.is_stopped:
                    break

                while self.is_paused:
                    time.sleep(0.5)
                    if self.is_stopped:
                        break

                record_idx = future_to_task[future]
                try:
                    result = future.result()
                    if result:
                        with file_lock:
                            with open(output_file, 'a', encoding='utf-8') as f:
                                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                        completed_count += 1
                    else:
                        failed_count += 1
                except Exception as e:
                    failed_count += 1
                    print(f"任务异常: {e}")

                if progress_callback:
                    progress_callback(already_completed + completed_count, total_tasks)

        return {
            "total": total_tasks,
            "completed": already_completed + completed_count,
            "failed": failed_count,
            "message": "评判完成" if not self.is_stopped else "评判已停止"
        }

    # ==================== 统计功能 ====================

    def run_statistics(
        self,
        judged_file: str,
        dataset_file: str,
        output_file: str
    ) -> Dict[str, Any]:
        """
        运行统计任务

        Args:
            judged_file: 评判结果JSONL文件
            dataset_file: 数据集JSON文件
            output_file: 统计输出文件

        Returns:
            统计结果
        """
        # 加载评判数据
        judged_data = defaultdict(list)
        with open(judged_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    prompt_hash = record.get("prompt_hash")
                    if prompt_hash:
                        judged_data[prompt_hash].append(record)

        # 加载数据集
        dataset_map = {}
        if os.path.exists(dataset_file):
            with open(dataset_file, 'r', encoding='utf-8') as f:
                dataset = json.load(f)

            for item in dataset:
                question = item.get("题目", "")
                prompt = [{"role": "user", "content": question}]
                prompt_hash = self._get_prompt_hash({"prompt": prompt})
                dataset_map[prompt_hash] = {
                    "学科类别": item.get("学科类别", "Unknown"),
                    "题目": question,
                    "标准答案": item.get("标准答案", ""),
                }

        # 计算统计
        total_stats = {
            "total_prompts": 0,
            "total_samples": 0,
            "correct_samples": 0,
            "accuracy": 0.0,
        }

        subject_stats = defaultdict(lambda: {
            "total_prompts": 0,
            "total_samples": 0,
            "correct_samples": 0,
            "prompt_accuracies": []
        })

        prompt_stats = []

        for prompt_hash, records in judged_data.items():
            dataset_info = dataset_map.get(prompt_hash, {})
            subject = dataset_info.get("学科类别", "Unknown")

            total_samples = len(records)
            correct_samples = sum(1 for r in records if r.get("is_correct", 0) == 1.0)
            accuracy = correct_samples / total_samples if total_samples > 0 else 0.0

            prompt_stat = {
                "prompt_hash": prompt_hash,
                "prompt_idx": records[0].get("prompt_idx", -1) if records else -1,
                "subject": subject,
                "question": dataset_info.get("题目", ""),
                "label": records[0].get("label", ""),
                "total_samples": total_samples,
                "correct_samples": correct_samples,
                "accuracy": accuracy,
            }
            prompt_stats.append(prompt_stat)

            total_stats["total_prompts"] += 1
            total_stats["total_samples"] += total_samples
            total_stats["correct_samples"] += correct_samples

            subject_stats[subject]["total_prompts"] += 1
            subject_stats[subject]["total_samples"] += total_samples
            subject_stats[subject]["correct_samples"] += correct_samples
            subject_stats[subject]["prompt_accuracies"].append(accuracy)

        # 计算总体准确率
        if total_stats["total_samples"] > 0:
            total_stats["accuracy"] = total_stats["correct_samples"] / total_stats["total_samples"]

        # 计算各学科准确率
        for subject in subject_stats:
            stats = subject_stats[subject]
            if stats["total_samples"] > 0:
                stats["accuracy"] = stats["correct_samples"] / stats["total_samples"]
            accuracies = stats["prompt_accuracies"]
            if accuracies:
                stats["avg_prompt_accuracy"] = sum(accuracies) / len(accuracies)
            del stats["prompt_accuracies"]

        result = {
            "total": total_stats,
            "by_subject": dict(subject_stats),
            "by_prompt": sorted(prompt_stats, key=lambda x: x.get("prompt_idx", -1)),
        }

        # 保存结果
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        return result

    # ==================== 辅助方法 ====================

    def _get_prompt_hash(self, prompt_data: Dict[str, Any]) -> str:
        prompt_str = json.dumps(prompt_data["prompt"], sort_keys=True, ensure_ascii=False)
        return hashlib.md5(prompt_str.encode('utf-8')).hexdigest()

    def _load_completed_samples(self, output_file: str) -> Dict[str, Set[int]]:
        completed = {}
        if not Path(output_file).exists():
            return completed

        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    result = json.loads(line)
                    prompt_hash = result.get("prompt_hash")
                    sample_idx = result.get("sample_idx")
                    if prompt_hash is not None and sample_idx is not None:
                        if prompt_hash not in completed:
                            completed[prompt_hash] = set()
                        completed[prompt_hash].add(sample_idx)
        except Exception as e:
            print(f"加载已完成采样时出错: {e}")

        return completed

    def _load_completed_judges(self, output_file: str) -> Set[str]:
        completed = set()
        if not Path(output_file).exists():
            return completed

        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    result = json.loads(line)
                    record_id = result.get("record_id")
                    if record_id:
                        completed.add(record_id)
        except Exception as e:
            print(f"加载已完成评判时出错: {e}")

        return completed

    def _build_judge_prompt(self, record: Dict[str, Any]) -> List[Dict[str, Any]]:
        prompt = record.get("prompt", [])
        response = record.get("response", "")
        label = record.get("label", "")

        if prompt and isinstance(prompt, list) and len(prompt) > 0:
            original_question = prompt[0].get("content", "")
        else:
            original_question = ""

        judge_prompt = f"""Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {original_question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {label}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available."""

        return [{"role": "user", "content": judge_prompt}]
