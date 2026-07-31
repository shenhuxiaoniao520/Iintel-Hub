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
    """从模型输出提取 JSON：容忍代码块包裹、前后多余文字；实在无法解析抛 LLMError。"""
    text = content.strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if match:
        text = match.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        block = re.search(r"\{.*\}", text, re.DOTALL)  # 模型在 JSON 前后加了废话时，提取最外层块
        if block:
            try:
                return json.loads(block.group(0))
            except json.JSONDecodeError:
                pass
        raise LLMError(f"模型输出的 JSON 无法解析: {text[:200]}")
