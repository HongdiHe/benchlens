import os
import sys
from openai import OpenAI
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import time, requests, json, re
import traceback
from zhipuai import ZhipuAI
import httpx
class ZhipuaiSampler:
    """
    Sample from TGI's completion API
    """

    def __init__(
        self,
        api_key,
        temperature=1.0,
        max_tokens=131072,
        top_k=40,
        top_p=0.95
    ):
        self.client = ZhipuAI(api_key=api_key)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.top_p = top_p

    def get_resp(self, message_list, top_p=-1, temperature=-1):
        for i in range(50):
            try:
                response = self.client.chat.completions.create(
                    model="glm-4.6",  # 填写需要调用的模型名称
                    messages=message_list,
                    sensitive_word_check={
                        "status":"DISABLE"
                    },
                    top_p=self.top_p,
                    # top_k=self.top_k,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    thinking={
                        "type":"enabled"
                    },
                    stream=True
                )
                output = ""
                reasoning_content = ""
                for chunk in response:
                    if chunk.choices[0].delta.content:
                        output += chunk.choices[0].delta.content
                    if chunk.choices[0].delta.reasoning_content:
                        reasoning_content += chunk.choices[0].delta.reasoning_content
                # print(chunk.choices[0].finish_reason)
                # print(chunk.usage)
                finish_reason = chunk.choices[0].finish_reason
                token_usage = chunk.usage
                output_deatils = {
                    "finish_reason": finish_reason,
                    "prompt_tokens": token_usage.prompt_tokens,
                    "completion_tokens": token_usage.completion_tokens,
                    "total_tokens": token_usage.total_tokens,
                    "reasoning_content": reasoning_content
                }
                # print(output)
                return output, output_deatils
            except Exception as e:
                print(f"Exception: {e}\nTraceback: {traceback.format_exc()}")
                time.sleep(10)
                continue
        print(f"failed, last exception: {e if 'e' in locals() else ''}")
        return ''


    def __call__(self, message_list: List[Dict[str, str]], top_p=-1, temperature=-1) -> str:
        return self.get_resp(message_list, top_p, temperature)

if __name__ == "__main__":
    sampler = ZhipuaiSampler(api_key="your glm key")
    print(sampler.get_resp([{"role": "user", "content": "Hi"}]))