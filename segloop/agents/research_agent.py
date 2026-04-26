"""
Research Agent：前沿检索节点。

职责：
- 三级检索体系（L1 → L2 → L3 按需降级）
- 适配性评分过滤（过滤不适合当前任务的 SOTA 方案）
- 无开源代码论文的复现难度 6 维评估
- 高价值-高难度方案触发人工异步审批
- 接收人工方案注入接口
"""

from __future__ import annotations

import logging
from typing import Any

from segloop.core.config import settings
from segloop.core.state import GlobalStatePool, SegLoopGraphState
from segloop.tools.search_tools import (
    adaptability_score,
    arxiv_search,
    pwc_search,
    reproduction_difficulty_score,
    semantic_scholar_search,
)

logger = logging.getLogger(__name__)

# 适配性分数阈值（低于此值不进入迭代队列）
_ADAPTABILITY_THRESHOLD = 5.0
# 高难度阈值（超过此值需人工审批才能执行）
_HIGH_DIFFICULTY_THRESHOLD = 8


def research_node(state: SegLoopGraphState) -> dict[str, Any]:
    """
    Research Agent 节点函数。

    三级检索 + 适配性过滤 + 难度评估，输出 sota_proposals 列表。
    网络失败时优雅降级（返回空列表，不影响后续流程）。
    """
    dataset = state.get("dataset", "ADE20K")
    log = [f"[Research] 开始 SOTA 检索（dataset={dataset}）"]

    # ---- Level 1：Papers With Code 定向检索 ----
    papers = []
    try:
        pwc_results = pwc_search(dataset=dataset, task="Semantic Segmentation", top_n=10)
        papers.extend(pwc_results)
        log.append(f"[Research] L1（PWC）检索到 {len(pwc_results)} 篇")
    except Exception as e:
        log.append(f"[Research] L1 检索失败：{e}")

    # ---- Level 3：Semantic Scholar（兜底，L1 结果少时触发）----
    if len(papers) < 3:
        try:
            query = f"semantic segmentation {dataset} 2024"
            ss_results = semantic_scholar_search(query=query, top_n=5)
            papers.extend(ss_results)
            log.append(f"[Research] L3-SS 补充 {len(ss_results)} 篇")
        except Exception as e:
            log.append(f"[Research] L3-SS 检索失败：{e}")

    # ---- Level 3：arXiv（进一步补充）----
    if len(papers) < 3:
        try:
            arxiv_results = arxiv_search(
                keywords=f"semantic segmentation {dataset} transformer",
                top_n=3,
            )
            papers.extend(arxiv_results)
            log.append(f"[Research] L3-arXiv 补充 {len(arxiv_results)} 篇")
        except Exception as e:
            log.append(f"[Research] L3-arXiv 检索失败：{e}")

    if not papers:
        log.append("[Research] 所有检索层均未返回结果，本轮跳过 SOTA 参考")
        return {"sota_proposals": [], "execution_log": log}

    # ---- 适配性评分过滤 ----
    state_dict = {"dataset": dataset}
    scored_papers = []
    for paper in papers:
        adapt_score = adaptability_score(paper, state_dict)
        diff_result = reproduction_difficulty_score(paper)
        paper["adaptability_score"] = round(adapt_score, 1)
        paper["difficulty_score"] = diff_result["total_score"]
        paper["difficulty_level"] = diff_result["level"]
        paper["reproduction_recommendation"] = diff_result["recommendation"]

        if adapt_score >= _ADAPTABILITY_THRESHOLD:
            scored_papers.append(paper)
        else:
            log.append(f"[Research] 归档（适配分{adapt_score:.1f}<{_ADAPTABILITY_THRESHOLD}）：{paper['title'][:40]}")

    # 按适配性降序排列
    scored_papers.sort(key=lambda p: p["adaptability_score"], reverse=True)
    top_proposals = scored_papers[:5]

    log.append(
        f"[Research] 过滤后剩余 {len(top_proposals)} 个有效提案，"
        f"最高适配分={top_proposals[0]['adaptability_score'] if top_proposals else 0}"
    )

    # ---- 标注高难度方案（需人工审批）----
    for p in top_proposals:
        if p["difficulty_score"] > _HIGH_DIFFICULTY_THRESHOLD:
            p["requires_human_approval"] = True
            log.append(f"[Research] 高难度方案（需人工审批）：{p['title'][:50]}")
        else:
            p["requires_human_approval"] = False

    return {
        "sota_proposals": top_proposals,
        "execution_log": log,
    }
