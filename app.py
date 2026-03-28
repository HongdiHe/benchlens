"""
BenchLens - LLM Document Evaluation Pipeline
Batch PDF processing with concurrent API calls, MD5 checkpointing,
and automated quality assessment.

Main application entry point with Gradio web UI for:
- Concurrent PDF processing with multi-API key pool (round-robin)
- Checkpoint recovery for interrupted runs (MD5 hash-based)
- Thread-safe JSONL output for concurrent writes
- Integrated evaluation pipeline (sampling → judging → statistics)

Usage:
    python app.py
    # Then open http://localhost:7860

Features:
- Concurrent PDF batch processing with ThreadPoolExecutor
- Multi-API key rotation and rate-limit handling
- MD5 checkpointing for automatic resumption
- Interactive Gradio web interface (no CLI required)
- Full evaluation pipeline integration
"""

import gradio as gr
import os
import time
import threading
from queue import Queue
from typing import List, Tuple
from datetime import datetime

from api_pool import PDFAPIProcessor
from pdf_processor import PDFManager
from result_manager import ResultManager
from data_converter import convert_qa_to_sample_format, convert_sample_to_dataset_format
from evaluation_pipeline import EvaluationPipeline


class PDFProcessorApp:
    """PDF处理应用"""

    def __init__(self) -> None:
        self.pdf_manager = PDFManager(default_directory="Chemistry Paperset-24")
        self.result_manager = None
        self.processor = None
        self.is_paused = False
        self.is_stopped = False
        self.eval_pipeline = EvaluationPipeline()

    # ==================== 评测流程方法 ====================

    def convert_to_sample_format(self, qa_file: str, output_file: str) -> str:
        """将问答对转换为采样格式"""
        try:
            count = convert_qa_to_sample_format(qa_file, output_file)
            # 同时生成数据集文件
            dataset_file = output_file.replace('.jsonl', '_dataset.json')
            convert_sample_to_dataset_format(output_file, dataset_file)
            return f"✅ 成功转换 {count} 个问题\n输出: {output_file}\n数据集: {dataset_file}"
        except Exception as e:
            return f"❌ 转换失败: {e}"

    def run_sampling_task(
        self,
        input_file: str,
        output_file: str,
        num_samples: int,
        num_workers: int,
        api_keys_text: str,
        temperature: float,
        progress=gr.Progress()
    ) -> str:
        """运行采样任务（使用智谱AI glm-4.6）"""
        try:
            # 解析API keys（支持换行或分号分隔）
            api_keys_text_normalized = api_keys_text.strip().replace(';', '\n')
            api_keys = [key.strip() for key in api_keys_text_normalized.split('\n') if key.strip()]

            if not api_keys:
                return "❌ 请输入至少一个智谱API Key"

            # 计算总并发数
            total_workers = len(api_keys) * int(num_workers)

            def progress_callback(completed, total):
                progress((completed, total), desc=f"采样进度: {completed}/{total}")

            result = self.eval_pipeline.run_sampling(
                input_file=input_file,
                output_file=output_file,
                num_samples=int(num_samples),
                num_workers=int(num_workers),
                api_keys=api_keys,
                temperature=temperature,
                progress_callback=progress_callback
            )

            return f"""✅ {result['message']}

📊 统计:
- 总任务: {result['total']}
- 已完成: {result['completed']}
- 失败: {result['failed']}
- 模型: glm-4.6
- 输出文件: {output_file}

🔑 API配置:
- API Key数量: {len(api_keys)}
- 每个Key并发数: {int(num_workers)}
- 总并发数: {total_workers}"""

        except Exception as e:
            return f"❌ 采样失败: {e}"

    def run_judging_task(
        self,
        input_file: str,
        output_file: str,
        num_workers: int,
        api_keys_text: str,
        base_url: str,
        model: str,
        progress=gr.Progress()
    ) -> str:
        """运行评判任务"""
        try:
            # 解析API keys（支持换行或分号分隔）
            api_keys_text_normalized = api_keys_text.strip().replace(';', '\n')
            api_keys = [key.strip() for key in api_keys_text_normalized.split('\n') if key.strip()]

            if not api_keys:
                return "❌ 请输入至少一个评判API Key"

            # 计算总并发数
            total_workers = len(api_keys) * int(num_workers)

            def progress_callback(completed, total):
                progress((completed, total), desc=f"评判进度: {completed}/{total}")

            result = self.eval_pipeline.run_judging(
                input_file=input_file,
                output_file=output_file,
                num_workers=int(num_workers),
                api_keys=api_keys,
                base_url=base_url,
                model=model,
                progress_callback=progress_callback
            )

            return f"""✅ {result['message']}

📊 统计:
- 总任务: {result['total']}
- 已完成: {result['completed']}
- 失败: {result['failed']}
- 模型: {model}
- 输出文件: {output_file}

🔑 API配置:
- API Key数量: {len(api_keys)}
- 每个Key并发数: {int(num_workers)}
- 总并发数: {total_workers}"""

        except Exception as e:
            return f"❌ 评判失败: {e}"

    def run_statistics_task(
        self,
        judged_file: str,
        dataset_file: str,
        output_file: str
    ) -> str:
        """运行统计任务"""
        try:
            result = self.eval_pipeline.run_statistics(
                judged_file=judged_file,
                dataset_file=dataset_file,
                output_file=output_file
            )

            total = result['total']
            subject_results = []
            for subject, stats in result['by_subject'].items():
                subject_results.append(
                    f"  - {subject}: {stats['accuracy']:.2%} ({stats['correct_samples']}/{stats['total_samples']})"
                )

            return f"""✅ 统计完成

📊 总体统计:
- 总问题数: {total['total_prompts']}
- 总样本数: {total['total_samples']}
- 正确样本: {total['correct_samples']}
- 总体准确率: {total['accuracy']:.2%}

📚 按学科:
{chr(10).join(subject_results)}

💾 结果已保存到: {output_file}"""

        except Exception as e:
            return f"❌ 统计失败: {e}"

    def pause_eval(self) -> str:
        self.eval_pipeline.pause()
        return "⏸️ 评测已暂停"

    def resume_eval(self) -> str:
        self.eval_pipeline.resume()
        return "▶️ 评测已继续"

    def stop_eval(self) -> str:
        self.eval_pipeline.stop()
        return "⏹️ 评测已停止"

    def pause_processing(self) -> str:
        """暂停处理"""
        self.is_paused = True
        return "⏸️ 已暂停，点击继续恢复处理"

    def resume_processing(self) -> str:
        """继续处理"""
        self.is_paused = False
        return "▶️ 已继续处理"

    def stop_processing(self) -> str:
        """停止处理"""
        self.is_stopped = True
        self.is_paused = False
        return "⏹️ 已停止处理"

    def load_default_pdfs(self) -> Tuple[str, List[str]]:
        """
        加载默认目录中的PDF文件

        Returns:
            状态信息和PDF文件列表
        """
        try:
            pdf_files = self.pdf_manager.get_default_pdfs()
            if pdf_files:
                summary = self.pdf_manager.get_file_size_summary(pdf_files)
                status = f"✅ 找到 {summary['total_files']} 个PDF文件，总大小: {summary['total_size_mb']} MB"
                return status, pdf_files
            else:
                return "⚠️ 未找到PDF文件", []
        except Exception as e:
            return f"❌ 加载失败: {e}", []

    def scan_custom_directory(self, directory: str) -> Tuple[str, List[str]]:
        """
        扫描自定义目录

        Args:
            directory: 目录路径

        Returns:
            状态信息和PDF文件列表
        """
        try:
            if not directory or not os.path.exists(directory):
                return "❌ 目录不存在", []

            pdf_files = self.pdf_manager.find_pdfs_in_directory(directory, recursive=False)
            if pdf_files:
                summary = self.pdf_manager.get_file_size_summary(pdf_files)
                status = f"✅ 找到 {summary['total_files']} 个PDF文件，总大小: {summary['total_size_mb']} MB"
                return status, pdf_files
            else:
                return "⚠️ 目录中没有PDF文件", []
        except Exception as e:
            return f"❌ 扫描失败: {e}", []

    def process_pdfs(
        self,
        pdf_files: List[str],
        api_keys_text: str,
        api_url: str,
        model: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
        output_filename: str,
        progress=gr.Progress()
    ) -> Tuple[str, str]:
        """
        处理PDF文件

        Args:
            pdf_files: PDF文件路径列表
            api_keys_text: API密钥（每行一个）
            api_url: API URL
            model: 模型名称
            prompt: 提示词
            temperature: 温度参数
            max_tokens: 最大token
            timeout: 超时时间
            output_filename: 输出文件名
            progress: 进度条

        Returns:
            处理状态和结果摘要
        """
        try:
            # 验证输入
            if not pdf_files:
                return "❌ 请先选择PDF文件", ""

            if not api_keys_text.strip():
                return "❌ 请输入至少一个API Key", ""

            if not api_url.strip():
                return "❌ 请输入API URL", ""

            if not prompt.strip():
                return "❌ 请输入提示词", ""

            # 解析API keys（支持换行或分号分隔）
            # 先把分号替换成换行，然后按换行分割
            api_keys_text_normalized = api_keys_text.strip().replace(';', '\n')
            api_keys = [key.strip() for key in api_keys_text_normalized.split('\n') if key.strip()]
            if not api_keys:
                return "❌ 没有有效的API Key", ""

            # 打印识别到的 API key 数量（调试用）
            print(f"识别到 {len(api_keys)} 个 API Key")

            # 过滤有效的PDF文件
            valid_pdfs = self.pdf_manager.filter_valid_pdfs(pdf_files)
            if not valid_pdfs:
                return "❌ 没有有效的PDF文件", ""

            # 初始化处理器
            self.processor = PDFAPIProcessor(
                api_keys=api_keys,
                api_url=api_url,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout
            )

            # 初始化结果管理器
            self.result_manager = ResultManager(output_file=output_filename)

            # 重置状态
            self.is_paused = False
            self.is_stopped = False

            # 开始处理
            progress(0, desc="开始处理...")
            start_time = datetime.now()

            # 使用队列实现并发处理
            task_queue = Queue()
            results = []
            results_lock = threading.Lock()
            total = len(valid_pdfs)
            completed = [0]  # 用列表以便在闭包中修改

            # 将所有PDF放入队列
            for pdf_path in valid_pdfs:
                task_queue.put(pdf_path)

            def worker():
                """工作线程：从队列取任务处理"""
                while True:
                    # 检查是否停止
                    if self.is_stopped:
                        break

                    # 检查是否暂停
                    while self.is_paused:
                        time.sleep(0.5)
                        if self.is_stopped:
                            return

                    try:
                        # 非阻塞获取任务
                        pdf_path = task_queue.get_nowait()
                    except Exception:
                        # 队列空了，退出
                        break

                    # 处理PDF
                    print(f"开始处理: {os.path.basename(pdf_path)}")
                    result = self.processor.process_single_pdf(pdf_path, prompt)

                    with results_lock:
                        results.append(result)
                        completed[0] += 1
                        progress((completed[0], total), desc=f"已完成 {completed[0]}/{total}")

                    task_queue.task_done()

            # 创建工作线程（数量等于API key数量）
            num_workers = len(api_keys)
            threads = []
            for _ in range(num_workers):
                t = threading.Thread(target=worker)
                t.start()
                threads.append(t)

            # 等待所有线程完成
            for t in threads:
                t.join()

            # 处理结果
            self.result_manager.add_results_batch(results)

            # 保存结果
            output_file = self.result_manager.save_to_json()

            # 统计信息
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            success_count = sum(1 for r in results if r.get("success"))
            fail_count = len(results) - success_count

            summary = self.result_manager.get_summary()

            status_msg = f"""
✅ 处理完成！

📊 统计信息:
- 总文件数: {len(results)}
- 成功: {success_count}
- 失败: {fail_count}
- 提取的问答对: {summary['total_items']}
- 耗时: {duration:.2f} 秒
- 输出文件: {output_file}

🔑 API使用:
- API Key数量: {len(api_keys)}
- 并发数: {len(api_keys)}
"""

            # 生成详细结果
            detailed_results = []
            for result in results:
                pdf_name = os.path.basename(result.get('pdf_path', ''))
                if result.get('success'):
                    detailed_results.append(f"✅ {pdf_name}")
                else:
                    error = result.get('error', '未知错误')
                    detailed_results.append(f"❌ {pdf_name} - {error}")

            detailed_msg = "\n".join(detailed_results)

            return status_msg, detailed_msg

        except Exception as e:
            return f"❌ 处理失败: {str(e)}", ""


def create_interface() -> gr.Blocks:
    """创建Gradio界面"""
    app = PDFProcessorApp()

    with gr.Blocks(title="PDF批量处理系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 📄 PDF批量处理系统

        使用大模型API并发处理多个PDF文件，自动提取问答对并汇总到JSON文件。
        """)

        with gr.Tab("📁 文件选择"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 方式1: 加载默认目录")
                    load_default_btn = gr.Button("🔄 加载默认PDF目录", variant="primary")
                    default_status = gr.Textbox(label="状态", interactive=False)

                with gr.Column():
                    gr.Markdown("### 方式2: 自定义目录")
                    custom_dir_input = gr.Textbox(
                        label="目录路径",
                        placeholder="输入PDF目录路径",
                        value="Chemistry Paperset-24"
                    )
                    scan_dir_btn = gr.Button("🔍 扫描目录", variant="secondary")
                    scan_status = gr.Textbox(label="状态", interactive=False)

            pdf_files_list = gr.State([])
            gr.Markdown("### 已选择的PDF文件")
            pdf_display = gr.Dataframe(
                headers=["文件名"],
                label="PDF列表",
                interactive=False,
                wrap=True
            )

        with gr.Tab("⚙️ API配置"):
            with gr.Row():
                with gr.Column():
                    api_keys_input = gr.Textbox(
                        label="API Keys (每行一个，或用分号;分隔)",
                        placeholder="sk-xxx;sk-yyy;sk-zzz 或换行分隔",
                        lines=8,
                        max_lines=15
                    )
                    api_url_input = gr.Textbox(
                        label="API URL",
                        placeholder="https://api.openai.com/v1/responses",
                        value="https://api.openai.com/v1/responses"
                    )
                    model_input = gr.Textbox(
                        label="模型名称",
                        placeholder="gpt-5-mini-2025-08-07",
                        value="gpt-5-mini-2025-08-07"
                    )

                with gr.Column():
                    prompt_input = gr.Textbox(
                        label="Prompt 提示词",
                        placeholder="请从这个PDF中提取问答对...",
                        lines=8,
                        value="请仔细阅读这个PDF文档，提取其中的问答对。请以JSON格式返回，包含id, question, answer, category等字段。"
                    )

        with gr.Tab("🎛️ 模型参数"):
            with gr.Row():
                temperature_input = gr.Slider(
                    label="Temperature (温度)",
                    minimum=0.0,
                    maximum=2.0,
                    value=0.7,
                    step=0.1
                )
                max_tokens_input = gr.Slider(
                    label="Max Tokens (最大输出token)",
                    minimum=100,
                    maximum=8000,
                    value=2000,
                    step=100
                )

            with gr.Row():
                timeout_input = gr.Slider(
                    label="Timeout (超时时间，秒)",
                    minimum=10,
                    maximum=600,
                    value=180,
                    step=10
                )
                output_filename_input = gr.Textbox(
                    label="输出文件名",
                    value="output_qa_pairs.json"
                )

        with gr.Tab("🚀 开始处理"):
            gr.Markdown("### 准备就绪，点击开始处理")

            with gr.Row():
                process_btn = gr.Button("▶️ 开始处理", variant="primary", size="lg")
                pause_btn = gr.Button("⏸️ 暂停", variant="secondary")
                resume_btn = gr.Button("▶️ 继续", variant="secondary")
                stop_btn = gr.Button("⏹️ 停止", variant="stop")

            control_status = gr.Textbox(
                label="控制状态",
                lines=1,
                interactive=False
            )

            processing_status = gr.Textbox(
                label="处理状态",
                lines=12,
                interactive=False
            )

            detailed_results = gr.Textbox(
                label="详细结果",
                lines=15,
                interactive=False
            )

        # ==================== 评测流程标签页 ====================
        with gr.Tab("📊 评测流程"):
            gr.Markdown("""
            ### 评测流程
            完成PDF处理后，可以进行模型评测：数据转换 → 采样 → 评判 → 统计
            """)

            with gr.Accordion("1️⃣ 数据转换", open=True):
                with gr.Row():
                    convert_input = gr.Textbox(
                        label="问答对文件",
                        value="output_qa_pairs.json",
                        placeholder="PDF处理输出的JSON文件"
                    )
                    convert_output = gr.Textbox(
                        label="采样输入文件",
                        value="data/sample.jsonl",
                        placeholder="输出的JSONL文件"
                    )
                convert_btn = gr.Button("🔄 转换格式", variant="secondary")
                convert_status = gr.Textbox(label="转换状态", interactive=False)

            with gr.Accordion("2️⃣ 采样配置（智谱AI glm-4.6）", open=False):
                with gr.Row():
                    sample_input = gr.Textbox(
                        label="输入文件",
                        value="data/sample.jsonl"
                    )
                    sample_output = gr.Textbox(
                        label="输出文件",
                        value="data/sampled_output.jsonl"
                    )
                with gr.Row():
                    sample_num = gr.Slider(
                        label="每题采样次数",
                        minimum=1,
                        maximum=32,
                        value=16,
                        step=1
                    )
                    sample_workers = gr.Slider(
                        label="每个API Key的并发线程数（官方限制每个key最多5并发）",
                        minimum=1,
                        maximum=5,
                        value=5,
                        step=1
                    )
                with gr.Row():
                    sample_api_keys = gr.Textbox(
                        label="智谱API Keys (每行一个，或用分号;分隔)",
                        placeholder="输入多个智谱API Key以提高并发\n例如: key1;key2;key3 或换行分隔",
                        lines=5,
                        max_lines=10
                    )
                    sample_temp = gr.Slider(
                        label="Temperature",
                        minimum=0.0,
                        maximum=2.0,
                        value=1.0,
                        step=0.1
                    )
                gr.Markdown("💡 **提示**: 总并发数 = API Key数量 × 每个Key的并发数。例如：3个Key × 5并发 = 15总并发")
                sample_btn = gr.Button("🎯 开始采样", variant="primary")
                sample_status = gr.Textbox(label="采样状态", lines=8, interactive=False)

            with gr.Accordion("3️⃣ 评判配置", open=False):
                with gr.Row():
                    judge_input = gr.Textbox(
                        label="输入文件",
                        value="data/sampled_output.jsonl"
                    )
                    judge_output = gr.Textbox(
                        label="输出文件",
                        value="data/judged_output.jsonl"
                    )
                with gr.Row():
                    judge_workers = gr.Slider(
                        label="每个API Key的并发线程数",
                        minimum=1,
                        maximum=50,
                        value=10,
                        step=1
                    )
                with gr.Row():
                    judge_api_keys = gr.Textbox(
                        label="评判API Keys (每行一个，或用分号;分隔)",
                        placeholder="输入多个评判API Key以提高并发\n例如: key1;key2;key3 或换行分隔",
                        lines=5,
                        max_lines=10
                    )
                with gr.Row():
                    judge_base_url = gr.Textbox(
                        label="评判API URL",
                        value="https://api.openai.com/v1",
                        placeholder="API Base URL"
                    )
                    judge_model = gr.Textbox(
                        label="评判模型",
                        value="gpt-5-mini-2025-08-07",
                        placeholder="用于评判的模型"
                    )
                gr.Markdown("💡 **提示**: 总并发数 = API Key数量 × 每个Key的并发数。例如：3个Key × 10并发 = 30总并发")
                judge_btn = gr.Button("⚖️ 开始评判", variant="primary")
                judge_status = gr.Textbox(label="评判状态", lines=8, interactive=False)

            with gr.Accordion("4️⃣ 统计结果", open=False):
                with gr.Row():
                    stats_judged = gr.Textbox(
                        label="评判结果文件",
                        value="data/judged_output.jsonl"
                    )
                    stats_dataset = gr.Textbox(
                        label="数据集文件",
                        value="data/sample_dataset.json"
                    )
                stats_output = gr.Textbox(
                    label="统计输出文件",
                    value="data/statistics.json"
                )
                stats_btn = gr.Button("📈 生成统计", variant="primary")
                stats_result = gr.Textbox(label="统计结果", lines=15, interactive=False)

            with gr.Row():
                eval_pause_btn = gr.Button("⏸️ 暂停", variant="secondary")
                eval_resume_btn = gr.Button("▶️ 继续", variant="secondary")
                eval_stop_btn = gr.Button("⏹️ 停止", variant="stop")
            eval_control_status = gr.Textbox(label="控制状态", lines=1, interactive=False)

        # 事件处理
        def update_pdf_display(pdf_files):
            if not pdf_files:
                return []
            return [[os.path.basename(f)] for f in pdf_files]

        # 加载默认PDF
        load_default_btn.click(
            fn=app.load_default_pdfs,
            outputs=[default_status, pdf_files_list]
        ).then(
            fn=update_pdf_display,
            inputs=[pdf_files_list],
            outputs=[pdf_display]
        )

        # 扫描自定义目录
        scan_dir_btn.click(
            fn=app.scan_custom_directory,
            inputs=[custom_dir_input],
            outputs=[scan_status, pdf_files_list]
        ).then(
            fn=update_pdf_display,
            inputs=[pdf_files_list],
            outputs=[pdf_display]
        )

        # 处理PDF
        process_btn.click(
            fn=app.process_pdfs,
            inputs=[
                pdf_files_list,
                api_keys_input,
                api_url_input,
                model_input,
                prompt_input,
                temperature_input,
                max_tokens_input,
                timeout_input,
                output_filename_input
            ],
            outputs=[processing_status, detailed_results]
        )

        # 控制按钮
        pause_btn.click(
            fn=app.pause_processing,
            outputs=[control_status]
        )

        resume_btn.click(
            fn=app.resume_processing,
            outputs=[control_status]
        )

        stop_btn.click(
            fn=app.stop_processing,
            outputs=[control_status]
        )

        # ==================== 评测流程事件 ====================
        # 数据转换
        convert_btn.click(
            fn=app.convert_to_sample_format,
            inputs=[convert_input, convert_output],
            outputs=[convert_status]
        )

        # 采样（智谱AI）
        sample_btn.click(
            fn=app.run_sampling_task,
            inputs=[
                sample_input, sample_output, sample_num, sample_workers,
                sample_api_keys, sample_temp
            ],
            outputs=[sample_status]
        )

        # 评判
        judge_btn.click(
            fn=app.run_judging_task,
            inputs=[
                judge_input, judge_output, judge_workers,
                judge_api_keys, judge_base_url, judge_model
            ],
            outputs=[judge_status]
        )

        # 统计
        stats_btn.click(
            fn=app.run_statistics_task,
            inputs=[stats_judged, stats_dataset, stats_output],
            outputs=[stats_result]
        )

        # 评测控制按钮
        eval_pause_btn.click(
            fn=app.pause_eval,
            outputs=[eval_control_status]
        )

        eval_resume_btn.click(
            fn=app.resume_eval,
            outputs=[eval_control_status]
        )

        eval_stop_btn.click(
            fn=app.stop_eval,
            outputs=[eval_control_status]
        )

    return demo


if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
