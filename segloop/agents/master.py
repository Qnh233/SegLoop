"""
Master Agent：全局管控节点。

职责：
- 从全局状态池读取上下文（历史版本、最优指标、经验预警）
- 综合 SOTA 建议与经验提示，调用 LLM 生成本轮迭代假设
- 判断是否需要人工介入（高价值-高难度方案）
- 判断迭代终止条件
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from segloop.core.config import settings
from segloop.core.llm import llm_call, render_prompt
from segloop.core.state import GlobalStatePool, HumanReviewRequest, SegLoopGraphState

logger = logging.getLogger(__name__)


def master_node(state: SegLoopGraphState) -> dict[str, Any]:
    """
    Master Agent 节点函数。

    输入：当前图状态（含经验库预警、SOTA 建议、历史指标）
    输出：迭代假设（iteration_hypothesis）或人工介入请求
    """
    pool = GlobalStatePool.load(settings.state_pool_path)
    log = [f"[Master] Round {state['current_round'] + 1} 开始，当前最优 mIoU={pool.best_miou:.2f}"]

    # ---- 检查终止条件 ----
    if _should_stop(state, pool):
        reason = _stop_reason(state, pool)
        log.append(f"[Master] 终止条件满足：{reason}")
        return {
            "execution_log": log,
            "train_status": "done",  # 用 done 标志终止
        }

    # ---- 准备 LLM 上下文 ----
    previous_metrics = _get_previous_metrics(pool)
    prompt = render_prompt(
        "master.j2",
        round_number=state["current_round"] + 1,
        dataset=state["dataset"],
        best_miou=pool.best_miou,
        best_version=pool.best_version,
        target_miou=state["target_miou"],
        remaining_rounds=state["max_rounds"] - state["current_round"],
        previous_metrics=previous_metrics,
        failure_warnings=state.get("failure_warnings") or [],
        success_hints=state.get("success_hints") or [],
        sota_proposals=state.get("sota_proposals") or [],
    )

    log.append("[Master] 调用 LLM 生成迭代假设...")
    try:
        response = llm_call(
            system_prompt="你是 SegLoop 系统的 Master Agent，负责为语义分割实验生成迭代假设。",
            user_prompt=prompt,
        )
        hypothesis = _parse_hypothesis(response)
        log.append(f"[Master] 假设生成完成：{hypothesis.get('description', '')[:80]}")
    except Exception as e:
        logger.error("Master Agent LLM 调用失败：%s", e)
        # 降级为规则策略：使用简单调参策略
        hypothesis = _fallback_hypothesis(pool)
        log.append(f"[Master] LLM 失败，使用降级策略：{hypothesis['description']}")

    # ---- 判断是否需要人工审批（高价值-高难度 SOTA 方案）----
    human_review_needed = False
    human_review_reason = None
    human_review_context = None

    risk_level = hypothesis.get("risk_level", "low")
    source = hypothesis.get("source", "reasoning")

    if source == "sota_proposal" and risk_level == "high":
        human_review_needed = True
        human_review_reason = "高价值-高难度 SOTA 方案，需要人工审批后才能执行"
        human_review_context = {
            "hypothesis": hypothesis,
            "sota_proposals": state.get("sota_proposals", []),
        }
        # 记录到持久化状态
        pool.add_human_review_request(HumanReviewRequest(
            request_id=str(uuid.uuid4())[:8],
            reason=human_review_reason,
            context=human_review_context or {},
        ))
        pool.save(settings.state_pool_path)
        log.append("[Master] 高难度 SOTA 方案，触发人工审批等待")

    # ---- 更新全局状态池 ----
    next_version = pool.next_main_version_id()
    pool.current_round += 1
    pool.save(settings.state_pool_path)

    return {
        "current_version": next_version,
        "iteration_hypothesis": hypothesis,
        "human_review_requested": human_review_needed,
        "human_review_reason": human_review_reason,
        "human_review_context": human_review_context,
        "retry_count": 0,
        "train_status": "pending",
        "error_message": None,
        "error_type": None,
        "metrics": None,
        "execution_log": log,
    }


def _should_stop(state: SegLoopGraphState, pool: GlobalStatePool) -> bool:
    """判断是否满足终止条件"""
    if state["current_round"] >= state["max_rounds"]:
        return True
    if pool.best_miou >= state["target_miou"] and state["target_miou"] > 0:
        return True
    return False


def _stop_reason(state: SegLoopGraphState, pool: GlobalStatePool) -> str:
    """返回终止原因描述"""
    if state["current_round"] >= state["max_rounds"]:
        return f"达到最大迭代轮次 {state['max_rounds']}"
    if pool.best_miou >= state["target_miou"]:
        return f"已达到目标 mIoU {state['target_miou']:.2f}（当前最优 {pool.best_miou:.2f}）"
    return "未知终止原因"


def _get_previous_metrics(pool: GlobalStatePool) -> dict | None:
    """获取最近一个成功版本的指标摘要"""
    for v in reversed(pool.versions):
        if v.status == "success" and v.version != "v0.0":
            return {
                "version": v.version,
                "miou": v.miou,
                "hypothesis": v.hypothesis,
            }
    return None


def _parse_hypothesis(llm_response: str) -> dict:
    """从 LLM 输出解析 JSON 假设，失败时返回降级结果"""
    # 尝试提取 JSON 块
    import re
    json_match = re.search(r"\{.*\}", llm_response, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    # 无法解析，使用降级结构
    return {
        "description": llm_response[:200],
        "config_changes": {"category": "schedule", "changes": []},
        "expected_improvement": "未知",
        "risk_level": "low",
        "source": "reasoning",
    }


def _fallback_hypothesis(pool: GlobalStatePool) -> dict:
    """
    LLM 不可用时的降级迭代策略。

    简单规则：按顺序轮换调参策略（降低 lr → 切换 scheduler → 增加 epoch）
    """
    strategies = [
        {
            "description": "将学习率降低为当前值的 0.5 倍，使用 cosine schedule",
            "config_changes": {
                "category": "schedule",
                "changes": [
                    {"key": "optim_wrapper.optimizer.lr", "value": "auto_halve", "reason": "降低 lr 稳定训练"},
                    {"key": "param_scheduler", "value": "cosine", "reason": "cosine schedule 通常更稳定"},
                ],
            },
            "expected_improvement": "训练稳定性提升，避免 loss 震荡",
            "risk_level": "low",
            "source": "fallback_rule",
        },
        {
            "description": "增加训练 epoch 至原来的 1.5 倍",
            "config_changes": {
                "category": "schedule",
                "changes": [
                    {"key": "train_cfg.max_iters", "value": "auto_scale_1.5x", "reason": "更充分的训练"},
                ],
            },
            "expected_improvement": "模型收敛更充分",
            "risk_level": "low",
            "source": "fallback_rule",
        },
        {
            "description": "在数据增强中增加 RandomFlip 和 RandomRotate",
            "config_changes": {
                "category": "data_aug",
                "changes": [
                    {"key": "train_pipeline", "value": "add_random_rotate", "reason": "增强数据多样性"},
                ],
            },
            "expected_improvement": "提升模型对旋转变换的鲁棒性",
            "risk_level": "low",
            "source": "fallback_rule",
        },
    ]
    # 按轮次循环选择策略
    idx = pool.current_round % len(strategies)
    return strategies[idx]
