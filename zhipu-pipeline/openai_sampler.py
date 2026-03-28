import os
import sys
from openai import AsyncOpenAI
from typing import Any, Dict, List, Optional, Set, Tuple, Union, cast
import time
import json
import traceback
import asyncio
import httpx


class OpenAISampler:
    """
    Sample from OpenAI's API using AsyncOpenAI
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_tokens: int = 16384,
        top_p: float = 0.95,
        proxy: Optional[str] = None,
    ):
        """
        初始化 OpenAI 采样器
        
        Args:
            api_key: OpenAI API key，如果为 None 则从环境变量 OPENAI_API_KEY 读取
            base_url: API base URL，如果为 None 则使用默认值
            model: 模型名称，默认 "gpt-4o"
            temperature: 采样温度，默认 1.0
            max_tokens: 最大生成 token 数，默认 131072
            top_p: nucleus sampling 参数，默认 0.95
            proxy: 代理设置，如果为 None 则不使用代理
        """
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")

        # 保存初始化参数，在每次调用时创建客户端以避免事件循环冲突
        self.api_key = api_key
        self.base_url = base_url
        self.proxy = proxy
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p

    async def get_resp(self, message_list: List[Dict[str, Any]], top_p: float = -1, temperature: float = -1) -> Tuple[str, Dict[str, Any]]:
        """
        获取响应，参考 test_gateway.py 的实现

        Args:
            message_list: 消息列表，格式为 [{"role": "user", "content": "..."}]
            top_p: 如果 >= 0 则覆盖默认 top_p
            temperature: 如果 >= 0 则覆盖默认 temperature

        Returns:
            (output, output_details) 元组
        """
        use_top_p = top_p if top_p >= 0 else self.top_p
        use_temperature = temperature if temperature >= 0 else self.temperature

        # 在每次调用时创建客户端，避免事件循环冲突
        http_client = httpx.AsyncClient(proxy=self.proxy) if self.proxy else None
        client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            http_client=http_client
        )

        try:
            last_exception = None
            for i in range(50):
                try:
                    # 参考 test_gateway.py，使用非流式响应
                    # 注意：某些模型只支持有限的参数，不支持 top_p 等参数
                    chat_completion = await client.chat.completions.create(
                        messages=cast(Any, message_list),  # 类型转换以兼容 OpenAI API
                        model=self.model,
                        temperature=use_temperature,
                        # top_p=use_top_p,  # 某些模型不支持此参数，已移除
                        max_completion_tokens=self.max_tokens  # 新版API使用 max_completion_tokens
                    )

                    # 直接从 chat_completion 获取输出，参考 test_gateway.py
                    output = chat_completion.choices[0].message.content
                    finish_reason = chat_completion.choices[0].finish_reason

                    # 获取思考过程（reasoning_content）
                    reasoning_content = ""
                    message = chat_completion.choices[0].message
                    # 尝试从 message 中获取思考过程
                    # 对于支持思考过程的模型，可能在不同的字段中
                    if hasattr(message, 'reasoning_content'):
                        reasoning_content = getattr(message, 'reasoning_content', '') or ""
                    elif hasattr(message, 'reasoning'):
                        reasoning_content = getattr(message, 'reasoning', '') or ""
                    # 如果 message 是 dict 类型，尝试从字典中获取
                    elif isinstance(message, dict):
                        reasoning_content = message.get('reasoning_content', '') or message.get('reasoning', '') or ""

                    # 从 chat_completion.usage 获取 token 使用情况
                    prompt_tokens = 0
                    completion_tokens = 0
                    total_tokens = 0

                    if chat_completion.usage:
                        prompt_tokens = getattr(chat_completion.usage, 'prompt_tokens', 0)
                        completion_tokens = getattr(chat_completion.usage, 'completion_tokens', 0)
                        total_tokens = getattr(chat_completion.usage, 'total_tokens', 0)

                    output_details: Dict[str, Any] = {
                        "finish_reason": finish_reason,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                        "reasoning_content": reasoning_content,
                    }

                    return output, output_details

                except Exception as e:
                    last_exception = e
                    print(f"Exception: {e}\nTraceback: {traceback.format_exc()}")
                    if i < 49:  # 不是最后一次重试
                        await asyncio.sleep(10)
                        continue

            # 所有重试都失败
            print(f"Failed after 50 retries, last exception: {last_exception if last_exception else 'Unknown'}")
            return '', {}
        finally:
            # 确保关闭客户端
            await client.close()
            if http_client:
                await http_client.aclose()

    def __call__(self, message_list: List[Dict[str, Any]], top_p: float = -1, temperature: float = -1) -> Tuple[str, Dict[str, Any]]:
        """
        使实例可调用，保持与 ZhipuaiSampler 的接口兼容（同步包装）
        """
        return asyncio.run(self.get_resp(message_list, top_p, temperature))


if __name__ == "__main__":
    sampler = OpenAISampler(api_key="your model key",base_url="your model url",model="your judge model")
    result = asyncio.run(sampler.get_resp([{"role": "user", "content": "Hi"}]))
    print(result)

