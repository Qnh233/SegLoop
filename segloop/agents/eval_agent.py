"""
评估分析 Agent。

职责：
- 解析训练日志，提取结构化指标
- 定位短板类别（mIoU 最低的类别）
- 按需生成可视化图片（仅针对最差 N 个类别，图片本地保存，不消耗 token）
- 生成版本 README（模板填充 90%，LLM 只生成"核心结论"一句）
- 更新全局状态池与消融汇总表
"""

from __future__ import annotations

import logging
from typing import Any

from segloop.core.config import settings
from segloop.core.llm import llm_call, render_prompt
from segloop.core.state import GlobalStatePool, VersionRecord, SegLoopGraphState
from segloop.tools.metric_tools import ablation_table_gen, metric_parse, vis_gen
from segloop.tools.version_tools import (
    config_diff,
    generate_version_readme,
    git_auto_commit,
    update_ablation_summary,
)

logger = logging.getLogger(__name__)


def eval_node(state: SegLoopGraphState) -> dict[str, Any]:
    """
    评估分析 Agent 节点函数。

    输入：训练完成的版本信息
    输出：metrics（结构化指标）、版本文档路径、状态池更新
    """
    version = state["current_version"]
    hypothesis = state.get("iteration_hypothesis") or {}
    log = [f"[Eval] 开始评估版本 {version}"]

    pool = GlobalStatePool.load(settings.state_pool_path)

    # ---- Step 1: 解析指标 ----
    log.append("[Eval] 解析训练日志...")
    metrics = metric_parse(version)
    if not metrics:
        log.append("[Eval] 指标解析失败，标记版本为 failed")
        pool.add_version(VersionRecord(
            version=version,
            miou=0.0,
            status="failed",
            hypothesis=hypothesis.get("description", ""),
            notes="指标解析失败",
        ))
        pool.save(settings.state_pool_path)
        return {
            "metrics": None,
            "train_status": "failed",
            "error_message": "指标解析失败：train.log 可能不完整",
            "error_type": "unknown",
            "execution_log": log,
        }

    miou = metrics["miou"]
    log.append(f"[Eval] mIoU={miou:.2f}，基线={pool.baseline_miou:.2f}，最优={pool.best_miou:.2f}")

    # ---- Step 2: 按需生成可视化（最差类别）----
    weak_classes = metrics.get("weak_classes", [])
    vis_paths = []
    if weak_classes:
        log.append(f"[Eval] 为最差 {len(weak_classes)} 个类别生成可视化...")
        try:
            vis_paths = vis_gen(version, weak_classes, n_images=3)
            log.append(f"[Eval] 可视化生成完成，共 {len(vis_paths)} 张")
        except Exception as e:
            log.append(f"[Eval] 可视化生成失败（非阻塞）：{e}")

    # ---- Step 3: LLM 生成核心结论（仅此处调用 LLM）----
    log.append("[Eval] 调用 LLM 生成实验结论（1句话）...")
    try:
        conclusion = _generate_conclusion(
            version=version,
            hypothesis=hypothesis.get("description", ""),
            miou=miou,
            baseline_miou=pool.baseline_miou,
            best_miou=pool.best_miou,
            metrics=metrics,
        )
    except Exception as e:
        logger.warning("结论生成失败，使用模板替代：%s", e)
        delta = miou - pool.baseline_miou
        conclusion = (
            f"本轮实验（{hypothesis.get('description', '未知假设'[:30])}）"
            f"获得 mIoU={miou:.2f}，"
            f"相比基线{'提升' if delta > 0 else '下降'} {abs(delta):.2f}。"
        )

    # ---- Step 4: 生成版本 README ----
    base_version = _find_base_version(pool)
    diff_path = config_diff(base_version, version)
    if diff_path:
        log.append(f"[Eval] Config diff 已生成：{diff_path}")

    failure_warnings = state.get("failure_warnings") or []
    generate_version_readme(
        version=version,
        base_version=base_version,
        hypothesis=hypothesis.get("description", ""),
        metrics=metrics,
        baseline_miou=pool.baseline_miou,
        best_miou=pool.best_miou,
        conclusion=conclusion,
        failure_warnings=failure_warnings,
    )
    log.append("[Eval] 版本 README 已生成")

    # ---- Step 5: 更新状态池 ----
    version_status = "success" if miou > 0 else "failed"
    pool.add_version(VersionRecord(
        version=version,
        miou=miou,
        status=version_status,
        hypothesis=hypothesis.get("description", ""),
        per_class_iou=metrics.get("per_class_iou", {}),
    ))
    pool.save(settings.state_pool_path)

    # ---- Step 6: 更新消融汇总表 ----
    update_ablation_summary(version, metrics, hypothesis.get("description", ""))

    # ---- Step 7: git commit ----
    commit_hash = git_auto_commit(version)
    if commit_hash:
        log.append(f"[Eval] Git commit 完成：{commit_hash}")

    log.append(f"[Eval] {version} 评估完成，mIoU={miou:.2f}")

    return {
        "metrics": metrics,
        "execution_log": log,
    }


def _generate_conclusion(
    version: str,
    hypothesis: str,
    miou: float,
    baseline_miou: float,
    best_miou: float,
    metrics: dict,
) -> str:
    """调用 LLM 生成一句话实验结论（token 消耗极低）"""
    delta = miou - baseline_miou
    delta_best = miou - best_miou
    improved = metrics.get("improved_classes", [])[:5]
    degraded = metrics.get("degraded_classes", [])[:5]

    prompt = render_prompt(
        "eval_conclusion.j2",
        version=version,
        hypothesis=hypothesis,
        miou=miou,
        baseline_miou=baseline_miou,
        delta=delta,
        best_miou=best_miou,
        delta_best=delta_best,
        improved_classes=improved,
        degraded_classes=degraded,
    )

    return llm_call(
        system_prompt="你是语义分割实验分析专家，用一句话精准总结实验发现。",
        user_prompt=prompt,
    ).strip()


def _find_base_version(pool: GlobalStatePool) -> str:
    """找到最近成功版本作为 diff 基础"""
    versions = [v for v in reversed(pool.versions) if v.status == "success"]
    if len(versions) >= 2:
        return versions[1].version  # 倒数第二个（最新的是当前版本）
    return "v0.0"
