"""
经验库操作工具集（pre_round_check / post_round_update）。

这两个函数作为 LangGraph 节点嵌入图的开头和结尾，
在不消耗 token 的情况下为 Master Agent 提供历史经验上下文。
"""

from __future__ import annotations

import logging
from typing import Any

from segloop.core.config import settings
from segloop.core.state import GlobalStatePool, SegLoopGraphState
from segloop.memory.experience_db import failure_db, success_db

logger = logging.getLogger(__name__)


# ============================================================
# pre_round_check：每轮迭代开始前的经验库预检索
# ============================================================


def pre_round_check(state: SegLoopGraphState) -> dict[str, Any]:
    """
    每轮迭代开始前，从双轨经验库检索相关历史经验。

    - 失败库：高精度检索，生成预警列表
    - 成功库：模糊检索，生成方向提示

    不调用 LLM，纯向量检索（token 零消耗）。
    """
    log = ["[PreCheck] 开始经验库预检索"]
    pool = GlobalStatePool.load(settings.state_pool_path)

    # 构造当前场景描述（用于检索）
    scene_description = _build_scene_description(state, pool)

    # ---- 检索失败库（预警）----
    failure_warnings = []
    try:
        failures = failure_db.query_similar(scene_description, n_results=3)
        for item in failures:
            meta = item.get("metadata", {})
            rule = meta.get("generalizable_rule", "")
            cause = meta.get("root_cause", "")
            if rule:
                failure_warnings.append(f"⚠ {rule}")
            elif cause:
                failure_warnings.append(f"⚠ 历史坑：{cause[:80]}")
        if failure_warnings:
            log.append(f"[PreCheck] 发现 {len(failure_warnings)} 条历史失败预警")
        else:
            log.append("[PreCheck] 失败库无相关预警")
    except Exception as e:
        logger.warning("失败库检索异常：%s", e)
        log.append(f"[PreCheck] 失败库检索异常（跳过）：{e}")

    # ---- 检索成功库（提示）----
    success_hints = []
    try:
        successes = success_db.query_similar(scene_description, n_results=3)
        for item in successes:
            meta = item.get("metadata", {})
            finding = meta.get("finding", "")
            delta = meta.get("delta_miou", 0)
            if finding and delta > 0:
                success_hints.append(f"✅ {finding}（+{delta:.2f} mIoU）")
        if success_hints:
            log.append(f"[PreCheck] 发现 {len(success_hints)} 条成功经验提示")
        else:
            log.append("[PreCheck] 成功库暂无相关提示")
    except Exception as e:
        logger.warning("成功库检索异常：%s", e)
        log.append(f"[PreCheck] 成功库检索异常（跳过）：{e}")

    return {
        "failure_warnings": failure_warnings,
        "success_hints": success_hints,
        "execution_log": log,
    }


# ============================================================
# post_round_update：每轮迭代结束后的经验库更新
# ============================================================


def post_round_update(state: SegLoopGraphState) -> dict[str, Any]:
    """
    每轮迭代结束后，根据结果提取候选经验条目。

    - 成功：提取候选规律，推送到待确认队列（由 review_cli 处理）
    - 失败：创建失败快照，等待人工填写复盘卡

    不直接写入经验库（需人工确认）。
    """
    log = ["[PostUpdate] 迭代结束，处理经验更新"]
    version = state.get("current_version", "unknown")
    metrics = state.get("metrics")
    train_status = state.get("train_status", "")
    pool = GlobalStatePool.load(settings.state_pool_path)

    if train_status == "success" and metrics:
        miou = metrics.get("miou", 0.0)
        delta = miou - pool.baseline_miou

        # 只有显著提升（> 0.5 mIoU）才提取候选规律
        if delta > 0.5:
            hypothesis = state.get("iteration_hypothesis") or {}
            candidate = {
                "version": version,
                "condition": {
                    "dataset": state["dataset"],
                    "baseline": pool.baseline_miou,
                    "best_before": pool.best_miou,
                },
                "finding": hypothesis.get("description", "未记录"),
                "delta_miou": delta,
                "note": f"来自 {version}，假设：{hypothesis.get('description', '')[:100]}",
            }
            # 保存候选条目到待确认文件（不直接入库）
            _save_pending_success(candidate)
            log.append(f"[PostUpdate] 成功规律候选已保存（delta={delta:.2f}），等待人工确认入库")
        else:
            log.append(f"[PostUpdate] mIoU 增量 {delta:.2f} < 0.5，不提取规律")

    elif train_status == "failed":
        # 创建失败快照（等待人工填写复盘卡）
        snapshot = {
            "version": version,
            "error_type": state.get("error_type", "unknown"),
            "error_message": (state.get("error_message") or "")[:500],
            "debug_history": state.get("debug_history", [])[-3:],
            "train_config_path": state.get("train_config_path"),
        }
        _save_failure_snapshot(version, snapshot)
        log.append(f"[PostUpdate] 失败快照已保存（{version}），请运行 `segloop review --version {version}` 填写复盘卡")

    return {
        "execution_log": log,
        "current_round": state.get("current_round", 0) + 1,
    }


# ============================================================
# 辅助函数
# ============================================================


def _build_scene_description(state: SegLoopGraphState, pool: GlobalStatePool) -> str:
    """构造用于向量检索的场景描述文本"""
    return (
        f"数据集={state.get('dataset', 'ADE20K')} "
        f"任务=语义分割 "
        f"当前mIoU={pool.best_miou:.2f} "
        f"基线=UperNet-R50 "
        f"框架=mmsegmentation"
    )


def _save_pending_success(candidate: dict) -> None:
    """将成功候选条目保存到待确认文件"""
    import json
    pending_dir = settings.experiments_dir / "pending_confirmations"
    pending_dir.mkdir(parents=True, exist_ok=True)
    version = candidate.get("version", "unknown")
    path = pending_dir / f"success_{version}.json"
    path.write_text(json.dumps(candidate, indent=2, ensure_ascii=False), encoding="utf-8")


def _save_failure_snapshot(version: str, snapshot: dict) -> None:
    """将失败快照保存到文件（等待人工填写复盘卡）"""
    import json
    snapshot_path = settings.get_version_dir(version) / "failure_snapshot.json"
    snapshot_path.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
