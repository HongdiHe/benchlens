#!/usr/bin/env python3
"""
统计评判结果脚本
按照 prompt 聚合结果，统计正确率分布，可按学科细分
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict
import hashlib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def get_prompt_hash(prompt: List[Dict[str, Any]]) -> str:
    """计算 prompt 的 hash 值"""
    prompt_str = json.dumps(prompt, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(prompt_str.encode('utf-8')).hexdigest()


def load_judged_data(judged_file: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    加载评判结果，按 prompt_hash 聚合
    
    Returns:
        Dict[prompt_hash, List[records]]: 按 prompt 聚合的记录
    """
    judged_data = defaultdict(list)
    
    with open(judged_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                prompt_hash = record.get("prompt_hash")
                if prompt_hash:
                    judged_data[prompt_hash].append(record)
            except json.JSONDecodeError:
                continue
    
    return dict(judged_data)


def load_dataset(dataset_file: str) -> Dict[str, Dict[str, Any]]:
    """
    加载数据集，建立 prompt 到学科信息的映射
    
    Returns:
        Dict[prompt_hash, dataset_info]: prompt hash 到数据集信息的映射
    """
    dataset_map = {}
    
    with open(dataset_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    for item in dataset:
        # 构建 prompt
        question = item.get("题目", "")
        prompt = [{"role": "user", "content": question}]
        prompt_hash = get_prompt_hash(prompt)
        
        dataset_map[prompt_hash] = {
            "学科类别": item.get("学科类别", "Unknown"),
            "题目": question,
            "标准答案": item.get("标准答案", ""),
        }
    
    return dataset_map


def calculate_statistics(
    judged_data: Dict[str, List[Dict[str, Any]]],
    dataset_map: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    计算统计信息
    
    Returns:
        包含总体统计和按学科统计的字典
    """
    # 总体统计
    total_stats = {
        "total_prompts": 0,
        "total_samples": 0,
        "correct_samples": 0,
        "accuracy": 0.0,
    }
    
    # 按 prompt 的统计
    prompt_stats = []
    
    # 按学科的统计
    def default_subject_stat():
        return {
            "total_prompts": 0,
            "total_samples": 0,
            "correct_samples": 0,
            "accuracy": 0.0,
            "prompt_accuracies": []
        }
    subject_stats: Dict[str, Dict[str, Any]] = defaultdict(default_subject_stat)
    
    for prompt_hash, records in judged_data.items():
        # 获取学科信息
        dataset_info = dataset_map.get(prompt_hash, {})
        subject = dataset_info.get("学科类别", "Unknown")
        
        # 统计该 prompt
        total_samples = len(records)
        correct_samples = sum(1 for r in records if r.get("is_correct", 0) == 1.0)
        accuracy = correct_samples / total_samples if total_samples > 0 else 0.0
        
        prompt_stat = {
            "prompt_hash": prompt_hash,
            "prompt_idx": records[0].get("prompt_idx", -1) if records else -1,
            "subject": subject,
            "question": dataset_info.get("题目", ""),
            "label":records[0].get("label", ""),   
            "total_samples": total_samples,
            "correct_samples": correct_samples,
            "accuracy": accuracy,
        }
        prompt_stats.append(prompt_stat)
        
        # 更新总体统计
        total_stats["total_prompts"] += 1
        total_stats["total_samples"] += total_samples
        total_stats["correct_samples"] += correct_samples
        
        # 更新学科统计
        subject_stats[subject]["total_prompts"] += 1
        subject_stats[subject]["total_samples"] += total_samples
        subject_stats[subject]["correct_samples"] += correct_samples
        subject_stats[subject]["prompt_accuracies"].append(accuracy)
    
    # 计算总体准确率
    total_stats["accuracy"] = (
        total_stats["correct_samples"] / total_stats["total_samples"]
        if total_stats["total_samples"] > 0 else 0.0
    )
    
    # 计算总体正确率分布
    total_distribution = defaultdict(int)
    for prompt_stat in prompt_stats:
        key = f"{prompt_stat['correct_samples']}/{prompt_stat['total_samples']}"
        total_distribution[key] += 1
    # 按正确率排序（正确样本数/总样本数）
    total_stats["accuracy_distribution"] = dict(sorted(
        total_distribution.items(),
        key=lambda x: (
            int(x[0].split('/')[0]) / int(x[0].split('/')[1]) if '/' in x[0] and int(x[0].split('/')[1]) > 0 else 0
        )
    ))
    
    # 计算各学科准确率
    for subject in subject_stats:
        stats = subject_stats[subject]
        stats["accuracy"] = (
            stats["correct_samples"] / stats["total_samples"]
            if stats["total_samples"] > 0 else 0.0
        )
        # 计算 prompt 准确率的统计信息
        accuracies = stats["prompt_accuracies"]
        if accuracies:
            stats["min_prompt_accuracy"] = min(accuracies)
            stats["max_prompt_accuracy"] = max(accuracies)
            stats["avg_prompt_accuracy"] = sum(accuracies) / len(accuracies)
            stats["median_prompt_accuracy"] = sorted(accuracies)[len(accuracies) // 2]
        else:
            stats["min_prompt_accuracy"] = 0.0
            stats["max_prompt_accuracy"] = 0.0
            stats["avg_prompt_accuracy"] = 0.0
            stats["median_prompt_accuracy"] = 0.0
        
        # 计算该学科的正确率分布
        subject_distribution = defaultdict(int)
        for prompt_stat in prompt_stats:
            if prompt_stat["subject"] == subject:
                key = f"{prompt_stat['correct_samples']}/{prompt_stat['total_samples']}"
                subject_distribution[key] += 1
        # 按正确率排序（正确样本数/总样本数）
        stats["accuracy_distribution"] = dict(sorted(
            subject_distribution.items(),
            key=lambda x: (
                int(x[0].split('/')[0]) / int(x[0].split('/')[1]) if '/' in x[0] and int(x[0].split('/')[1]) > 0 else 0
            )
        ))
        
        del stats["prompt_accuracies"]  # 删除临时列表
    
    return {
        "total": total_stats,
        "by_subject": dict(subject_stats),
        "by_prompt": sorted(prompt_stats, key=lambda x: x.get("prompt_idx", -1)),
    }


def print_statistics(stats: Dict[str, Any], output_file: Optional[str] = None):
    """打印统计结果"""
    output_lines = []
    
    # 总体统计
    total = stats["total"]
    output_lines.append("=" * 80)
    output_lines.append("总体统计")
    output_lines.append("=" * 80)
    output_lines.append(f"总 prompt 数: {total['total_prompts']}")
    output_lines.append(f"总样本数: {total['total_samples']}")
    output_lines.append(f"正确样本数: {total['correct_samples']}")
    output_lines.append(f"总体准确率: {total['accuracy']:.2%}")
    output_lines.append("")
    
    # 总体正确率分布
    if "accuracy_distribution" in total:
        output_lines.append("总体 Prompt 正确率分布:")
        distribution = total["accuracy_distribution"]
        for key, count in distribution.items():
            percentage = (count / total['total_prompts'] * 100) if total['total_prompts'] > 0 else 0
            output_lines.append(f"  {key}: {count} 个 prompt ({percentage:.1f}%)")
        output_lines.append("")
    
    # 按学科统计
    by_subject = stats["by_subject"]
    output_lines.append("=" * 80)
    output_lines.append("按学科统计")
    output_lines.append("=" * 80)
    
    # 按准确率排序
    sorted_subjects = sorted(
        by_subject.items(),
        key=lambda x: x[1]["accuracy"],
        reverse=True
    )
    
    for subject, subject_stat in sorted_subjects:
        output_lines.append(f"\n学科: {subject}")
        output_lines.append(f"  Prompt 数: {subject_stat['total_prompts']}")
        output_lines.append(f"  总样本数: {subject_stat['total_samples']}")
        output_lines.append(f"  正确样本数: {subject_stat['correct_samples']}")
        output_lines.append(f"  学科准确率: {subject_stat['accuracy']:.2%}")
        output_lines.append(f"  Prompt 准确率统计:")
        output_lines.append(f"    平均: {subject_stat['avg_prompt_accuracy']:.2%}")
        output_lines.append(f"    中位数: {subject_stat['median_prompt_accuracy']:.2%}")
        output_lines.append(f"    最小值: {subject_stat['min_prompt_accuracy']:.2%}")
        output_lines.append(f"    最大值: {subject_stat['max_prompt_accuracy']:.2%}")
        
        # 学科正确率分布
        if "accuracy_distribution" in subject_stat:
            output_lines.append(f"  Prompt 正确率分布:")
            distribution = subject_stat["accuracy_distribution"]
            for key, count in distribution.items():
                percentage = (count / subject_stat['total_prompts'] * 100) if subject_stat['total_prompts'] > 0 else 0
                output_lines.append(f"    {key}: {count} 个 prompt ({percentage:.1f}%)")
    
    output_lines.append("")
    
    # 按 prompt 的详细统计
    output_lines.append("=" * 80)
    output_lines.append("按 Prompt 详细统计")
    output_lines.append("=" * 80)
    
    by_prompt = stats["by_prompt"]
    # 按准确率排序
    sorted_prompts = sorted(by_prompt, key=lambda x: x["accuracy"])
    
    output_lines.append(f"\n准确率最低的 10 个 Prompt:")
    for i, prompt_stat in enumerate(sorted_prompts[:10], 1):
        output_lines.append(
            f"  {i}. Prompt {prompt_stat['prompt_idx']} ({prompt_stat['subject']}): "
            f"{prompt_stat['accuracy']:.2%} "
            f"({prompt_stat['correct_samples']}/{prompt_stat['total_samples']})"
        )
        output_lines.append(f"     题目: {prompt_stat.get('question', 'N/A')}")
        output_lines.append(f"     标准答案: {prompt_stat.get('label', 'N/A')}")
        output_lines.append("")  # 空行分隔
    
    output_lines.append(f"\n准确率最高的 10 个 Prompt:")
    for i, prompt_stat in enumerate(sorted_prompts[-10:][::-1], 1):
        output_lines.append(
            f"  {i}. Prompt {prompt_stat['prompt_idx']} ({prompt_stat['subject']}): "
            f"{prompt_stat['accuracy']:.2%} "
            f"({prompt_stat['correct_samples']}/{prompt_stat['total_samples']})"
        )
        output_lines.append(f"     题目: {prompt_stat.get('question', 'N/A')}")
        output_lines.append(f"     标准答案: {prompt_stat.get('label', 'N/A')}")
        output_lines.append("")  # 空行分隔
    
    # 打印所有结果
    output_text = "\n".join(output_lines)
    print(output_text)
    
    # 保存到文件
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(output_text)
            # 同时保存 JSON 格式的详细数据
            json_file = output_file.replace('.txt', '.json')
            with open(json_file, 'w', encoding='utf-8') as jf:
                json.dump(stats, jf, ensure_ascii=False, indent=2)
        print(f"\n统计结果已保存到: {output_file}")
        print(f"详细 JSON 数据已保存到: {json_file}")


def plot_accuracy_distribution(stats: Dict[str, Any], output_dir: Optional[str] = None):
    """
    绘制正确率分布图表
    
    Args:
        stats: 统计结果字典
        output_dir: 输出目录，如果为 None 则不保存
    """
    # 绘制总体正确率分布
    if "accuracy_distribution" in stats["total"]:
        total_dist = stats["total"]["accuracy_distribution"]
        if total_dist:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            # 准备数据
            labels = list(total_dist.keys())
            counts = list(total_dist.values())
            
            # 绘制柱状图
            bars = ax.bar(range(len(labels)), counts, color='steelblue', alpha=0.7)
            
            # 设置标签和标题
            ax.set_xlabel('Accuracy (Correct/Total)', fontsize=12)
            ax.set_ylabel('Number of Prompts', fontsize=12)
            ax.set_title(f'Overall Prompt Accuracy Distribution (Total: {stats["total"]["total_prompts"]} Prompts)', fontsize=14, fontweight='bold')
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha='right')
            
            # 在柱子上显示数值
            for i, (bar, count) in enumerate(zip(bars, counts)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{count}',
                       ha='center', va='bottom', fontsize=9)
            
            # 添加网格
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            
            plt.tight_layout()
            
            if output_dir:
                output_path = Path(output_dir)
                output_path.mkdir(parents=True, exist_ok=True)
                plt.savefig(output_path / 'total_accuracy_distribution.png', dpi=300, bbox_inches='tight')
                print(f"Overall accuracy distribution chart saved to: {output_path / 'total_accuracy_distribution.png'}")
            else:
                plt.savefig('total_accuracy_distribution.png', dpi=300, bbox_inches='tight')
                print(f"Overall accuracy distribution chart saved to: total_accuracy_distribution.png")
            
            plt.close()
    
    # 绘制各学科正确率分布
    by_subject = stats["by_subject"]
    if by_subject:
        # 为每个学科创建子图
        n_subjects = len(by_subject)
        cols = 2
        rows = (n_subjects + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
        if n_subjects == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, (subject, subject_stat) in enumerate(sorted(by_subject.items())):
            ax = axes[idx]
            
            if "accuracy_distribution" in subject_stat and subject_stat["accuracy_distribution"]:
                dist = subject_stat["accuracy_distribution"]
                labels = list(dist.keys())
                counts = list(dist.values())
                
                bars = ax.bar(range(len(labels)), counts, color='coral', alpha=0.7)
                
                ax.set_xlabel('Accuracy (Correct/Total)', fontsize=10)
                ax.set_ylabel('Number of Prompts', fontsize=10)
                ax.set_title(f'{subject} Subject Accuracy Distribution\n(Total: {subject_stat["total_prompts"]} Prompts)', 
                           fontsize=11, fontweight='bold')
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
                
                # 在柱子上显示数值
                for bar, count in zip(bars, counts):
                    height = bar.get_height()
                    if height > 0:
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                               f'{count}',
                               ha='center', va='bottom', fontsize=8)
                
                ax.grid(axis='y', alpha=0.3, linestyle='--')
            else:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{subject} Subject', fontsize=11)
        
        # 隐藏多余的子图
        for idx in range(n_subjects, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path / 'subject_accuracy_distribution.png', dpi=300, bbox_inches='tight')
            print(f"Subject accuracy distribution chart saved to: {output_path / 'subject_accuracy_distribution.png'}")
        else:
            plt.savefig('subject_accuracy_distribution.png', dpi=300, bbox_inches='tight')
            print(f"Subject accuracy distribution chart saved to: subject_accuracy_distribution.png")
        
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="统计评判结果脚本")
    parser.add_argument(
        "--judged_file",
        type=str,
        default="data/judged_output.jsonl",
        help="评判结果文件路径 (默认: data/judged_output.jsonl)"
    )
    parser.add_argument(
        "--dataset_file",
        type=str,
        default="data/dataset.json",
        help="数据集文件路径 (默认: data/dataset.json)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="data/statistics.txt",
        help="输出统计文件路径 (默认: data/statistics.txt)"
    )
    parser.add_argument(
        "--plot_dir",
        type=str,
        default="data",
        help="图表输出目录 (默认: data)，如果为 None 则不生成图表"
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="不生成图表"
    )
    
    args = parser.parse_args()
    
    print(f"加载评判结果: {args.judged_file}")
    judged_data = load_judged_data(args.judged_file)
    print(f"共加载 {len(judged_data)} 个 prompt 的评判结果")
    
    print(f"加载数据集: {args.dataset_file}")
    dataset_map = load_dataset(args.dataset_file)
    print(f"共加载 {len(dataset_map)} 个 prompt 的数据集信息")
    
    print("计算统计信息...")
    stats = calculate_statistics(judged_data, dataset_map)
    
    print_statistics(stats, args.output_file)
    
    # 生成图表
    if not args.no_plot:
        print("\n生成图表...")
        plot_accuracy_distribution(stats, args.plot_dir)


if __name__ == "__main__":
    main()

