"""Configure LangChain's DeepSeek chat model."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek


def create_chat_model() -> ChatDeepSeek:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        raise ValueError("请在根目录 .env 中填写 DEEPSEEK_API_KEY")

    return ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL") or "deepseek-flash",
        temperature=0,
        timeout=120,
        max_tokens=4096,
        extra_body={"thinking": {"type": "disabled"}},
    )
