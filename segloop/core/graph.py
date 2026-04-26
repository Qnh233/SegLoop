"""
LangGraph 主图编排。

定义 SegLoop 的完整执行流程：
  pre_check → research → master → [human_review?] → data → train → [debug?] → eval → version → post_update → [continue?]

关键设计：
- 所有节点都是纯函数（输入状态 → 输出更新字典）
- 人工介入通过 interrupt() 实现：图暂停，等待外部 resume
- 训练节点内部轮询（阻塞），避免复杂的异步状态管理
- 终止判断在 master 节点内（检测到终止条件时 train_status="done"）
"""

from __future__ import annotations

import logging
from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from segloop.agents.data_agent import data_node
from segloop.agents.debug_agent import debug_node
from segloop.agents.eval_agent import eval_node
from segloop.agents.master import master_node
from segloop.agents.research_agent import research_node
from segloop.agents.train_agent import train_node
from segloop.core.state import GlobalStatePool, SegLoopGraphState
from segloop.core.config import settings
from segloop.tools.experience_tools import post_round_update, pre_round_check

logger = logging.getLogger(__name__)


# ============================================================
# 人工介入节点
# ============================================================


def human_review_node(state: SegLoopGraphState) -> dict:
    """
    人工介入节点。

    调用 LangGraph 的 interrupt()，图执行在此暂停，
    等待通过 graph.invoke(Command(resume=response), config) 恢复。

    interrupt 的参数会被传回给调用方（main.py 的 CLI 会展示给用户）。
    """
    review_context = {
        "reason": state.get("human_review_reason", "需要人工决策"),
        "version": state.get("current_version"),
        "error_type": state.get("error_type"),
        "hypothesis": state.get("iteration_hypothesis"),
        "debug_history": state.get("debug_history", [])[-3:],
    }

    # 暂停图执行，等待人工响应
    human_response = interrupt(review_context)

    return {
        "human_review_requested": False,
        "human_review_response": str(human_response),
        "execution_log": [f"[HumanReview] 人工介入完成，响应：{str(human_response)[:100]}"],
    }


# ============================================================
# 路由函数（条件边）
# ============================================================


def route_after_master(
    state: SegLoopGraphState,
) -> Literal["human_review", "data", "__end__"]:
    """Master 节点后的路由"""
    # train_status="done" 表示 Master 判断需要终止
    if state.get("train_status") == "done":
        return "__end__"
    if state.get("human_review_requested"):
        return "human_review"
    return "data"


def route_after_train(
    state: SegLoopGraphState,
) -> Literal["debug", "eval"]:
    """训练节点后的路由"""
    status = state.get("train_status", "")
    if status in ("failed", "oom_retry"):
        return "debug"
    return "eval"


def route_after_debug(
    state: SegLoopGraphState,
) -> Literal["train", "human_review"]:
    """Debug 节点后的路由"""
    if state.get("human_review_requested"):
        return "human_review"
    # 还有重试机会，回到训练节点
    return "train"


def route_after_human(
    state: SegLoopGraphState,
) -> Literal["data", "train", "master"]:
    """
    人工介入后的路由。

    根据人工响应内容决定下一步：
    - "retry" → 重新训练
    - "skip" → 跳过当前版本，回到 master 生成下一个假设
    - 其他（默认）→ 继续数据检查
    """
    response = (state.get("human_review_response") or "").lower().strip()
    if "retry" in response:
        return "train"
    if "skip" in response or "next" in response:
        return "master"
    return "data"


def route_after_post_update(
    state: SegLoopGraphState,
) -> Literal["pre_check", "__end__"]:
    """post_update 后决定是否继续下一轮"""
    pool = GlobalStatePool.load(settings.state_pool_path)
    current_round = state.get("current_round", 0)
    target_miou = state.get("target_miou", 0.0)

    if current_round >= state.get("max_rounds", 10):
        logger.info("达到最大轮次 %d，迭代结束", current_round)
        return "__end__"
    if target_miou > 0 and pool.best_miou >= target_miou:
        logger.info("已达到目标 mIoU %.2f，迭代结束", target_miou)
        return "__end__"
    return "pre_check"


# ============================================================
# 图构建
# ============================================================


def create_graph():
    """
    构建并编译 SegLoop LangGraph 主图。

    使用 MemorySaver 作为 checkpointer，支持图的暂停与恢复。
    """
    graph = StateGraph(SegLoopGraphState)

    # ---- 注册节点 ----
    graph.add_node("pre_check", pre_round_check)
    graph.add_node("research", research_node)
    graph.add_node("master", master_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("data", data_node)
    graph.add_node("train", train_node)
    graph.add_node("debug", debug_node)
    graph.add_node("eval", eval_node)
    graph.add_node("post_update", post_round_update)

    # ---- 入口 ----
    graph.add_edge(START, "pre_check")

    # ---- 顺序边 ----
    graph.add_edge("pre_check", "research")
    graph.add_edge("research", "master")
    graph.add_edge("data", "train")
    graph.add_edge("eval", "post_update")

    # ---- 条件边 ----
    graph.add_conditional_edges(
        "master",
        route_after_master,
        {"human_review": "human_review", "data": "data", "__end__": END},
    )

    graph.add_conditional_edges(
        "train",
        route_after_train,
        {"debug": "debug", "eval": "eval"},
    )

    graph.add_conditional_edges(
        "debug",
        route_after_debug,
        {"train": "train", "human_review": "human_review"},
    )

    graph.add_conditional_edges(
        "human_review",
        route_after_human,
        {"data": "data", "train": "train", "master": "master"},
    )

    graph.add_conditional_edges(
        "post_update",
        route_after_post_update,
        {"pre_check": "pre_check", "__end__": END},
    )

    # 使用 MemorySaver 支持 interrupt/resume（人工介入节点需要）
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


def build_initial_state(
    dataset: str,
    target_miou: float,
    max_rounds: int,
) -> SegLoopGraphState:
    """
    构建图的初始状态，从全局状态池读取关键字段。
    """
    pool = GlobalStatePool.load(settings.state_pool_path)

    return SegLoopGraphState(
        # 来自状态池
        current_round=pool.current_round,
        dataset=dataset,
        target_miou=target_miou,
        max_rounds=max_rounds,
        baseline_miou=pool.baseline_miou,
        best_version=pool.best_version,
        best_miou=pool.best_miou,
        # 当前轮次初始化
        current_version="",
        iteration_hypothesis=None,
        # 训练状态
        train_status="pending",
        train_pid=None,
        train_log_path=None,
        train_config_path=None,
        oom_reduce_count=0,
        # 评估
        metrics=None,
        # Debug
        error_message=None,
        error_type=None,
        retry_count=0,
        debug_history=[],
        # 人工介入
        human_review_requested=False,
        human_review_reason=None,
        human_review_context=None,
        human_review_response=None,
        # Research
        sota_proposals=None,
        # 经验库
        failure_warnings=None,
        success_hints=None,
        # 日志
        execution_log=[f"[Init] 初始化图状态，dataset={dataset}，target_miou={target_miou}"],
    )
