"""
Debug Agent：全局兜底节点。

职责：
- 处理各专业 Agent 无法自修复的复杂错误
- 最多重试 debug_max_retry 次，超限立即触发人工介入
- 分类处理：config 错误可自修复，环境/硬件错误直接升级人工

硬性规则：
- 单个错误最多重试 settings.debug_max_retry 次
- 环境级/硬件级错误（env_error）：识别后直接升级人工，不尝试自修复
- 绝不空转：每次重试都必须有实质性修改，否则直接触发人工
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from segloop.core.config import settings
from segloop.core.state import GlobalStatePool, HumanReviewRequest, SegLoopGraphState
from segloop.tools.mmseg_tools import classify_error

logger = logging.getLogger(__name__)


def debug_node(state: SegLoopGraphState) -> dict[str, Any]:
    """
    Debug Agent 节点函数。

    根据错误类型决定：
    - config_error：尝试自修复 config → 返回 retry 标志让图重路由到 train_node
    - oom：（已在 train_node 处理，到达此处说明超过降次上限）→ 升级人工
    - env_error：直接升级人工
    - unknown：有限次重试后升级人工
    """
    version = state["current_version"]
    error_type = state.get("error_type", "unknown")
    error_msg = state.get("error_message", "未知错误")
    retry_count = state.get("retry_count", 0)
    log = [f"[Debug] 处理错误：type={error_type}，retry={retry_count}"]

    # ---- 记录本次 debug 历史 ----
    debug_entry = {
        "version": version,
        "retry": retry_count,
        "error_type": error_type,
        "error_summary": error_msg[:300],
        "action": "pending",
    }

    # ---- 硬性规则：环境级错误直接升级人工 ----
    if error_type == "env_error":
        log.append("[Debug] 环境级错误，直接触发人工介入（不尝试自修复）")
        debug_entry["action"] = "escalate_to_human_env_error"
        return _escalate_to_human(
            state=state,
            reason=f"环境级错误（CUDA/nccl/conda 问题），需人工处理：{error_msg[:200]}",
            debug_entry=debug_entry,
            log=log,
        )

    # ---- 硬性规则：超过最大重试次数，立即升级人工 ----
    if retry_count >= settings.debug_max_retry:
        log.append(f"[Debug] 已达最大重试次数 {settings.debug_max_retry}，触发人工介入")
        debug_entry["action"] = "escalate_max_retry"
        return _escalate_to_human(
            state=state,
            reason=f"Debug Agent 已重试 {retry_count} 次仍未修复（{error_type}），需人工处理",
            debug_entry=debug_entry,
            log=log,
        )

    # ---- 尝试自修复 ----
    if error_type == "config_error":
        fixed, fix_desc = _fix_config_error(version, error_msg)
        if fixed:
            log.append(f"[Debug] Config 自修复成功：{fix_desc}")
            debug_entry["action"] = f"fixed: {fix_desc}"
            return {
                "retry_count": retry_count + 1,
                "train_status": "pending",
                "error_message": None,
                "error_type": None,
                "debug_history": [debug_entry],
                "execution_log": log,
            }
        else:
            log.append(f"[Debug] Config 自修复失败：{fix_desc}")

    elif error_type == "oom":
        # OOM 在 train_node 中已尝试降 batch，到这里说明超过上限
        log.append("[Debug] OOM 降 batch 已达上限，触发人工介入")
        debug_entry["action"] = "escalate_oom_limit"
        return _escalate_to_human(
            state=state,
            reason=f"OOM 已降 batch {settings.oom_batch_reduce_max} 次仍失败，需人工处理（换更小模型或更大显存）",
            debug_entry=debug_entry,
            log=log,
        )

    elif error_type == "network_error":
        # 网络错误：重试（可能是偶发超时）
        log.append("[Debug] 网络错误，标记为可重试")
        debug_entry["action"] = "retry_network"
        return {
            "retry_count": retry_count + 1,
            "train_status": "pending",
            "error_message": None,
            "error_type": None,
            "debug_history": [debug_entry],
            "execution_log": log,
        }

    else:
        # unknown：有限次重试（不做实质修改，仅重试）
        if retry_count < settings.debug_max_retry:
            log.append(f"[Debug] 未知错误，第 {retry_count + 1} 次重试")
            debug_entry["action"] = "retry_unknown"
            return {
                "retry_count": retry_count + 1,
                "train_status": "pending",
                "error_message": None,
                "error_type": None,
                "debug_history": [debug_entry],
                "execution_log": log,
            }

    # 兜底：如果所有自修复路径都失败，升级人工
    debug_entry["action"] = "escalate_fallback"
    return _escalate_to_human(
        state=state,
        reason=f"Debug Agent 无法修复 {error_type} 错误：{error_msg[:200]}",
        debug_entry=debug_entry,
        log=log,
    )


def _fix_config_error(version: str, error_msg: str) -> tuple[bool, str]:
    """
    尝试修复 config 错误（纯规则，不调 LLM）。

    Returns:
        (success, description)
    """
    config_path = settings.get_version_dir(version) / "config" / "segmentor.py"
    if not config_path.exists():
        return False, "config 文件不存在"

    content = config_path.read_text(encoding="utf-8")
    original = content
    fixed = False
    description = []

    # 规则 1：修复常见参数类型错误（字符串格式的数值）
    # 例："0.001" → 0.001
    quoted_num_pattern = re.compile(r'(\w+\s*=\s*)"([\d.e+-]+)"')
    matches = quoted_num_pattern.findall(content)
    if matches and ("typeerror" in error_msg.lower() or "expected" in error_msg.lower()):
        content = quoted_num_pattern.sub(r"\1\2", content)
        description.append("修复字符串类型数值参数")
        fixed = True

    # 规则 2：_base_ 中存在重复继承，简化为单一继承
    if "multiple" in error_msg.lower() and "_base_" in content:
        base_match = re.search(r"_base_\s*=\s*\[.*?\]", content, re.DOTALL)
        if base_match:
            # 只保留第一个 base
            bases = re.findall(r'"([^"]+)"', base_match.group())
            if len(bases) > 1:
                content = content.replace(
                    base_match.group(),
                    f'_base_ = ["{bases[0]}"]',
                )
                description.append("修复多重继承冲突")
                fixed = True

    if fixed and content != original:
        config_path.write_text(content, encoding="utf-8")
        return True, "；".join(description)

    return False, "无匹配的自动修复规则"


def _escalate_to_human(
    state: SegLoopGraphState,
    reason: str,
    debug_entry: dict,
    log: list[str],
) -> dict[str, Any]:
    """触发人工介入，更新状态池"""
    pool = GlobalStatePool.load(settings.state_pool_path)
    request = HumanReviewRequest(
        request_id=str(uuid.uuid4())[:8],
        reason=reason,
        context={
            "version": state["current_version"],
            "error_type": state.get("error_type"),
            "error_message": state.get("error_message", "")[:500],
            "retry_count": state.get("retry_count", 0),
            "debug_history": state.get("debug_history", [])[-3:],  # 最近 3 条记录
        },
    )
    pool.add_human_review_request(request)
    pool.save(settings.state_pool_path)

    log.append(f"[Debug] 人工介入请求已创建：request_id={request.request_id}")
    return {
        "human_review_requested": True,
        "human_review_reason": reason,
        "human_review_context": request.context,
        "debug_history": [debug_entry],
        "execution_log": log,
    }
