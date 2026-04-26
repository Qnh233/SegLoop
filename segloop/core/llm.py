"""
LLM 封装层。

提供统一的 LLM 调用接口，支持切换 Anthropic / OpenAI 后端。
所有 Agent 都通过此模块获取 LLM 实例，方便集中控制（如 token 统计、重试策略）。
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from segloop.core.config import settings

logger = logging.getLogger(__name__)

# Prompt 模板目录
_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


# ============================================================
# LLM 实例工厂
# ============================================================


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """获取全局 LLM 实例（懒加载，首次调用时初始化）"""
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=4096,
        )

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            max_tokens=4096,
        )

    raise ValueError(f"不支持的 LLM provider：{settings.llm_provider}")


# ============================================================
# Prompt 模板引擎
# ============================================================


def _get_jinja_env() -> Environment:
    """获取 Jinja2 模板环境"""
    return Environment(
        loader=FileSystemLoader(str(_PROMPTS_DIR)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_prompt(template_name: str, **kwargs) -> str:
    """
    渲染 Prompt 模板文件。

    Args:
        template_name: 模板文件名，如 "master.j2"
        **kwargs:      模板变量

    Returns:
        渲染后的提示词字符串
    """
    env = _get_jinja_env()
    template = env.get_template(template_name)
    return template.render(**kwargs)


# ============================================================
# LLM 调用封装（含重试和 token 统计）
# ============================================================


# 全局 token 统计（单次运行累计）
_token_stats = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}


def llm_call(
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 2,
    retry_delay: float = 2.0,
) -> str:
    """
    调用 LLM，含指数退避重试。

    Args:
        system_prompt: 系统提示词
        user_prompt:   用户提示词
        max_retries:   最大重试次数
        retry_delay:   初始重试间隔（秒）

    Returns:
        模型输出文本
    """
    llm = get_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = llm.invoke(messages)
            content = response.content

            # 更新 token 统计（langchain 会在 response_metadata 中提供）
            usage = getattr(response, "response_metadata", {}).get("usage", {})
            _token_stats["prompt_tokens"] += usage.get("input_tokens", 0)
            _token_stats["completion_tokens"] += usage.get("output_tokens", 0)
            _token_stats["calls"] += 1

            return content if isinstance(content, str) else str(content)

        except Exception as e:
            last_error = e
            if attempt < max_retries:
                wait = retry_delay * (2 ** attempt)
                logger.warning("LLM 调用失败（attempt=%d）：%s，%.1fs 后重试", attempt + 1, e, wait)
                time.sleep(wait)
            else:
                logger.error("LLM 调用失败，已达最大重试次数：%s", e)

    raise RuntimeError(f"LLM 调用最终失败：{last_error}") from last_error


def get_token_stats() -> dict:
    """获取当前 token 消耗统计"""
    return dict(_token_stats)


def reset_token_stats() -> None:
    """重置 token 统计（每轮迭代开始前调用）"""
    _token_stats.update({"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})
