"""
API池化管理模块
支持多个API key的轮询使用和并发调用管理
"""

import os
import threading
import time
import base64
from typing import List, Dict, Any, Optional
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed


class APIKeyPool:
    """API密钥池管理器"""

    def __init__(self, api_keys: List[str]):
        """
        初始化API密钥池

        Args:
            api_keys: API密钥列表
        """
        self.api_keys = api_keys
        self.current_index = 0
        self.lock = threading.Lock()

    def get_next_key(self) -> str:
        """
        轮询获取下一个API密钥

        Returns:
            API密钥
        """
        with self.lock:
            key = self.api_keys[self.current_index]
            self.current_index = (self.current_index + 1) % len(self.api_keys)
            return key


class PDFAPIProcessor:
    """PDF API处理器"""

    def __init__(
        self,
        api_keys: List[str],
        api_url: str,
        model: str = "gpt-4",
        temperature: float = 0.7,
        max_tokens: int = 2000,
        timeout: int = 60
    ):
        """
        初始化PDF API处理器

        Args:
            api_keys: API密钥列表
            api_url: API端点URL
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大token数
            timeout: 超时时间（秒）
        """
        self.api_pool = APIKeyPool(api_keys)
        self.api_url = api_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def process_single_pdf(
        self,
        pdf_path: str,
        prompt: str,
        retry_count: int = 3
    ) -> Optional[Dict[str, Any]]:
        """
        处理单个PDF文件

        Args:
            pdf_path: PDF文件路径
            prompt: 提示词
            retry_count: 重试次数

        Returns:
            API响应结果，失败返回None
        """
        api_key = self.api_pool.get_next_key()

        for attempt in range(retry_count):
            try:
                # 读取PDF文件并转换为base64
                with open(pdf_path, 'rb') as f:
                    pdf_content = f.read()
                    pdf_base64 = base64.b64encode(pdf_content).decode('utf-8')

                # 构建请求
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                }

                # 按照OpenAI官方 /v1/responses 格式构建请求体
                # 使用 Base64 编码的 PDF 文件
                pdf_filename = os.path.basename(pdf_path)
                payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": prompt
                                },
                                {
                                    "type": "input_file",
                                    "filename": pdf_filename,
                                    "file_data": f"data:application/pdf;base64,{pdf_base64}"
                                }
                            ]
                        }
                    ]
                }

                # 发送请求
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout
                )

                response.raise_for_status()
                result = response.json()

                # 打印返回的响应结构（调试用）
                print(f"API返回结构: {list(result.keys())}")

                return {
                    "success": True,
                    "pdf_path": pdf_path,
                    "response": result,
                    "api_key_used": f"***{api_key[-4:]}"  # 只记录最后4位
                }

            except requests.exceptions.Timeout:
                print(f"处理 {pdf_path} 超时 (尝试 {attempt + 1}/{retry_count})")
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)  # 指数退避
                    api_key = self.api_pool.get_next_key()  # 换一个key重试

            except requests.exceptions.RequestException as e:
                # 打印详细错误信息
                error_detail = ""
                if hasattr(e, 'response') and e.response is not None:
                    try:
                        error_detail = e.response.text
                    except (AttributeError, UnicodeDecodeError):
                        pass
                print(f"处理 {pdf_path} 出错: {e} (尝试 {attempt + 1}/{retry_count})")
                if error_detail:
                    print(f"  详细错误: {error_detail[:500]}")
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)
                    api_key = self.api_pool.get_next_key()

            except Exception as e:
                print(f"处理 {pdf_path} 时发生未知错误: {e}")
                break

        return {
            "success": False,
            "pdf_path": pdf_path,
            "error": "处理失败，已达到最大重试次数"
        }

    def process_multiple_pdfs(
        self,
        pdf_paths: List[str],
        prompt: str,
        max_workers: Optional[int] = None,
        progress_callback: Optional[callable] = None
    ) -> List[Dict[str, Any]]:
        """
        并发处理多个PDF文件

        Args:
            pdf_paths: PDF文件路径列表
            prompt: 提示词
            max_workers: 最大并发数（默认为API key数量）
            progress_callback: 进度回调函数

        Returns:
            处理结果列表
        """
        if max_workers is None:
            max_workers = len(self.api_pool.api_keys)

        results = []
        total = len(pdf_paths)
        completed = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_pdf = {
                executor.submit(self.process_single_pdf, pdf_path, prompt): pdf_path
                for pdf_path in pdf_paths
            }

            # 收集结果
            for future in as_completed(future_to_pdf):
                pdf_path = future_to_pdf[future]
                try:
                    result = future.result()
                    results.append(result)
                    completed += 1

                    if progress_callback:
                        progress_callback(completed, total, pdf_path)

                except Exception as e:
                    print(f"处理 {pdf_path} 时发生异常: {e}")
                    results.append({
                        "success": False,
                        "pdf_path": pdf_path,
                        "error": str(e)
                    })
                    completed += 1

                    if progress_callback:
                        progress_callback(completed, total, pdf_path)

        return results
