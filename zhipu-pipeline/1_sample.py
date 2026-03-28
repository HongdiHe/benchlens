#!/usr/bin/env python3
"""
多并发采样脚本
从 sample.jsonl 读取数据，对每个 prompt 进行指定数量的采样，边采样边存储
"""

import json
import argparse
from re import A
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple, Optional
import time
import hashlib
import os
from zhipuai_sampler import ZhipuaiSampler

class ConcurrentSampler:
    def __init__(self, num_workers: int = 10, output_file: str = "sampled_output.jsonl", api_key: Optional[str] = None):
        """
        初始化并发采样器
        
        Args:
            num_workers: 并发线程数
            output_file: 输出文件路径
            api_key: GLM API key，如果为 None 则从环境变量 GLM_API_KEY 读取
        """
        self.num_workers = num_workers
        self.output_file = output_file
        self.file_lock = threading.Lock()
        
        # 从参数或环境变量获取 API key
        api_key = api_key or os.getenv("GLM_API_KEY")
        if not api_key:
            raise ValueError("API key is required. Set GLM_API_KEY environment variable or pass --api_key parameter.")
        
        self.sampler = ZhipuaiSampler(api_key=api_key)
        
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
    
    def get_prompt_hash(self, prompt_data: Dict[str, Any]) -> str:
        """计算 prompt 的 hash 值，用于唯一标识"""
        prompt_str = json.dumps(prompt_data["prompt"], sort_keys=True, ensure_ascii=False)
        return hashlib.md5(prompt_str.encode('utf-8')).hexdigest()
    
    def load_completed_samples(self) -> Dict[str, Set[int]]:
        """
        加载已完成的采样统计
        
        Returns:
            Dict[prompt_hash, Set[sample_idx]]: 每个 prompt 已完成的采样索引集合
        """
        completed = {}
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
                        prompt_hash = result.get("prompt_hash")
                        sample_idx = result.get("sample_idx")
                        if prompt_hash is not None and sample_idx is not None:
                            if prompt_hash not in completed:
                                completed[prompt_hash] = set()
                            completed[prompt_hash].add(sample_idx)
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"警告: 加载已完成采样时出错: {e}")
        
        return completed
    
    def sample_one(self, prompt_data: Dict[str, Any], sample_idx: int, prompt_hash: str, prompt_idx: int) -> Optional[Dict[str, Any]]:
        """
        对单个 prompt 进行一次采样
        
        Args:
            prompt_data: 包含 prompt 的原始数据
            sample_idx: 采样序号
            prompt_hash: prompt 的 hash 值
            prompt_idx: prompt 的索引（用于日志）
            
        Returns:
            采样结果字典
        """
        message_list = prompt_data["prompt"]
        
        try:
            output, output_details = self.sampler.get_resp(message_list)
            
            result = {
                "prompt": message_list,
                "prompt_hash": prompt_hash,
                "prompt_idx": prompt_idx,
                "sample_idx": sample_idx,
                "response": output,
                "details": output_details,
                "label": prompt_data.get("label", ""),
                "metadata": prompt_data.get("metadata", {})
            }
            return result
        except Exception as e:
            print(f"采样失败 (prompt_idx={prompt_idx}, sample_idx={sample_idx}): {e}")
            return None
    
    def write_result(self, result: Dict[str, Any]):
        """线程安全地写入结果到文件"""
        if result is None:
            return
            
        with self.file_lock:
            with open(self.output_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                f.flush()  # 立即刷新，确保数据写入磁盘
    
    def run(self, input_file: str, num_samples_per_prompt: int, resume: bool = True):
        """
        运行采样任务 - 全局并发采样所有任务
        
        Args:
            input_file: 输入文件路径
            num_samples_per_prompt: 每个 prompt 需要采样的数量
            resume: 是否启用续采功能（默认: True）
        """
        print(f"加载输入文件: {input_file}")
        data = self.load_input_data(input_file)
        print(f"共加载 {len(data)} 条 prompt")
        
        # 加载已完成的采样统计
        completed_samples = {}
        if resume:
            print(f"检查已完成的采样...")
            completed_samples = self.load_completed_samples()
            if completed_samples:
                total_completed = sum(len(indices) for indices in completed_samples.values())
                print(f"发现 {len(completed_samples)} 个 prompt 已有采样记录，共 {total_completed} 条已完成采样")
            else:
                print("未发现已完成采样，将从头开始")
        else:
            # 如果不续采，清空输出文件
            with open(self.output_file, 'w', encoding='utf-8') as f:
                pass
            print("续采功能已禁用，将从头开始采样")
        
        # 收集所有需要采样的任务
        tasks = []
        for prompt_idx, prompt_data in enumerate(data):
            prompt_hash = self.get_prompt_hash(prompt_data)
            completed_indices = completed_samples.get(prompt_hash, set())
            
            # 收集该 prompt 需要采样的所有任务
            for sample_idx in range(num_samples_per_prompt):
                if sample_idx not in completed_indices:
                    tasks.append((prompt_idx, prompt_data, prompt_hash, sample_idx))
        
        total_tasks = len(data) * num_samples_per_prompt
        already_completed = total_tasks - len(tasks)
        
        if not tasks:
            print(f"所有任务已完成！共 {total_tasks} 条样本")
            return
        
        print(f"开始全局并发采样")
        print(f"  总任务数: {total_tasks} 条")
        print(f"  已完成: {already_completed} 条")
        print(f"  待采样: {len(tasks)} 条")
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
            for prompt_idx, prompt_data, prompt_hash, sample_idx in tasks:
                future = executor.submit(
                    self.sample_one, 
                    prompt_data, 
                    sample_idx, 
                    prompt_hash, 
                    prompt_idx
                )
                future_to_task[future] = (prompt_idx, sample_idx)
            
            # 处理完成的任务
            for future in as_completed(future_to_task):
                prompt_idx, sample_idx = future_to_task[future]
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
                    print(f"任务执行异常 (prompt_idx={prompt_idx}, sample_idx={sample_idx}): {e}")
        
        total_elapsed = time.time() - total_start_time
        total_done = already_completed + completed_count
        
        print("-" * 50)
        print(f"全部完成！")
        print(f"  总任务数: {total_tasks} 条")
        print(f"  已完成: {total_done} 条 (本次新增 {completed_count} 条)")
        print(f"  失败: {failed_count} 条")
        print(f"  总耗时: {total_elapsed:.2f} 秒")
        print(f"  平均速度: {completed_count / total_elapsed:.2f} 条/秒")
        print(f"结果已保存到: {self.output_file}")


def main():
    parser = argparse.ArgumentParser(description="多并发采样脚本")
    parser.add_argument(
        "--input_file",
        type=str,
        default="data/sample.jsonl",
        help="输入文件路径 (默认: data/sample.jsonl)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="data/sampled_output.jsonl",
        help="输出文件路径 (默认: data/sampled_output.jsonl)"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default = 16,
        help="每个 prompt 需要采样的数量"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=50,
        help="并发线程数 (默认: 10)"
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
        help="禁用中断续采功能，从头开始采样"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="GLM API key (默认: 从环境变量 GLM_API_KEY 读取)"
    )
    
    args = parser.parse_args()
    
    sampler = ConcurrentSampler(
        num_workers=args.num_workers,
        output_file=args.output_file,
        api_key=args.api_key
    )
    
    sampler.run(
        input_file=args.input_file,
        num_samples_per_prompt=args.num_samples,
        resume=args.resume
    )


if __name__ == "__main__":
    main()

