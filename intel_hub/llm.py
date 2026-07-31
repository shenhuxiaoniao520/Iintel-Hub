"""DeepSeek(OpenAI 兼容) 聊天接口客户端。"""
from __future__ import annotations

import json
import os
import re

import httpx

BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")


class LLMError(RuntimeError):
    pass


def chat_json(system: str, user: str, temperature: float = 0.3, timeout: float = 90.0) -> dict:
    """要求模型输出 JSON 的对话调用，返回解析后的 dict。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMError("未设置 DEEPSEEK_API_KEY（可写入项目根目录的 .env）")

    resp = httpx.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return parse_json(content)


def parse_json(content: str) -> dict:
    """从模型输出提取 JSON，容忍 ```json 代码块包裹。"""
    text = content.strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if match:
        text = match.group(1).strip()
    return json.loads(text)
