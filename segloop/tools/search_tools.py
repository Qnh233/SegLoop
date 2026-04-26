"""
学术检索工具集。

实现三级检索体系：
  Level 1（优先）：Papers With Code API + CVF Open Access
  Level 2（兜底）：本地分割领域 RAG 向量库（由 experience_db 提供）
  Level 3（补充）：Semantic Scholar API + arXiv API

所有外部请求均含超时和重试，网络失败不影响主流程。
"""

from __future__ import annotations

import logging
import time
from typing import Optional
from urllib.parse import quote

import requests

from segloop.core.config import settings

logger = logging.getLogger(__name__)

# 请求超时与重试配置
_TIMEOUT = 15  # 秒
_MAX_RETRIES = 2
_RETRY_DELAY = 2.0


# ============================================================
# Level 1：Papers With Code API
# ============================================================


def pwc_search(
    dataset: str,
    task: str = "Semantic Segmentation",
    top_n: int = 10,
) -> list[dict]:
    """
    从 Papers With Code SOTA 榜单检索最新论文。

    Args:
        dataset: 数据集名称，如 "ADE20K"
        task:    任务名称
        top_n:   最多返回条数

    Returns:
        论文列表，每项包含 {title, description, arxiv_url, github_url, metric_miou, ...}
    """
    url = f"{settings.pwc_api_base}/sota/"
    params = {
        "task": task,
        "dataset": dataset,
        "format": "json",
    }
    try:
        resp = _safe_get(url, params=params)
        if resp is None:
            return []

        results = resp.json().get("results", [])[:top_n]
        papers = []
        for row in results:
            paper = row.get("paper", {})
            papers.append({
                "title": paper.get("title", ""),
                "description": paper.get("abstract", "")[:300],
                "arxiv_url": paper.get("url_abs", ""),
                "github_url": paper.get("url_pdf", ""),
                "metric_miou": _extract_miou(row.get("metrics", {})),
                "source": "papers_with_code",
                "open_source": bool(paper.get("url_pdf")),
            })
        logger.info("PWC 检索到 %d 篇论文（dataset=%s）", len(papers), dataset)
        return papers

    except Exception as e:
        logger.warning("PWC 检索失败：%s", e)
        return []


def _extract_miou(metrics: dict) -> float:
    """从 PWC metrics 字典中提取 mIoU 值"""
    for k, v in metrics.items():
        if "iou" in k.lower() or "miou" in k.lower():
            try:
                return float(str(v).replace("%", ""))
            except (ValueError, TypeError):
                pass
    return 0.0


# ============================================================
# Level 3：Semantic Scholar API
# ============================================================


def semantic_scholar_search(
    query: str,
    top_n: int = 5,
    year_from: int = 2022,
) -> list[dict]:
    """
    通过 Semantic Scholar API 检索论文。

    Args:
        query:     检索关键词，如 "semantic segmentation ADE20K transformer"
        top_n:     最多返回条数
        year_from: 只检索该年份之后的论文

    Returns:
        论文列表
    """
    url = f"{settings.semantic_scholar_api_base}/paper/search"
    params = {
        "query": query,
        "limit": top_n,
        "fields": "title,abstract,year,externalIds,openAccessPdf",
        "year": f"{year_from}-",
    }
    try:
        resp = _safe_get(url, params=params)
        if resp is None:
            return []

        papers = []
        for item in resp.json().get("data", []):
            arxiv_id = item.get("externalIds", {}).get("ArXiv", "")
            papers.append({
                "title": item.get("title", ""),
                "description": (item.get("abstract") or "")[:300],
                "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "",
                "github_url": "",
                "metric_miou": 0.0,
                "source": "semantic_scholar",
                "open_source": bool(item.get("openAccessPdf")),
            })
        logger.info("Semantic Scholar 检索到 %d 篇（query=%s）", len(papers), query[:30])
        return papers

    except Exception as e:
        logger.warning("Semantic Scholar 检索失败：%s", e)
        return []


# ============================================================
# Level 3：arXiv API
# ============================================================


def arxiv_search(
    keywords: str,
    top_n: int = 5,
) -> list[dict]:
    """
    通过 arXiv API 检索预印本论文（作为补充来源）。

    Args:
        keywords: 检索关键词
        top_n:    最多返回条数

    Returns:
        论文列表
    """
    url = f"{settings.arxiv_api_base}/query"
    params = {
        "search_query": f"all:{quote(keywords)}",
        "start": 0,
        "max_results": top_n,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    try:
        resp = _safe_get(url, params=params)
        if resp is None:
            return []

        # arXiv 返回 Atom XML，简单解析
        import xml.etree.ElementTree as ET
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        papers = []
        for entry in root.findall("atom:entry", ns):
            title = entry.findtext("atom:title", "", ns).strip()
            abstract = entry.findtext("atom:summary", "", ns).strip()[:300]
            link = next(
                (l.get("href", "") for l in entry.findall("atom:link", ns) if l.get("rel") == "alternate"),
                "",
            )
            papers.append({
                "title": title,
                "description": abstract,
                "arxiv_url": link,
                "github_url": "",
                "metric_miou": 0.0,
                "source": "arxiv",
                "open_source": False,
            })

        logger.info("arXiv 检索到 %d 篇（keywords=%s）", len(papers), keywords[:30])
        return papers

    except Exception as e:
        logger.warning("arXiv 检索失败：%s", e)
        return []


# ============================================================
# 适配性评分（4 维）
# ============================================================


def adaptability_score(paper: dict, state: dict) -> float:
    """
    计算论文对当前任务的适配性分数（0-10）。

    4 个维度：
    1. 数据集规模匹配（小数据集 SOTA 不一定适合大数据集，反之亦然）
    2. 计算资源可行性（模型大小/参数量是否合理）
    3. 任务场景匹配（自动驾驶 SOTA ≠ 室内场景最优）
    4. 与当前短板的相关性（论文是否针对当前模型的弱类别）

    Returns:
        0-10 的适配性分数，分数越高越适合当前任务
    """
    score = 5.0  # 基础分

    description = (paper.get("description") or "").lower()
    title = (paper.get("title") or "").lower()
    dataset = (state.get("dataset") or "ADE20K").lower()
    combined = title + " " + description

    # 维度 1：数据集名称匹配
    if dataset.lower() in combined:
        score += 2.0
    elif any(kw in combined for kw in ["ade20k", "cityscapes", "pascal", "coco"]):
        score += 0.5

    # 维度 2：避免超重量级模型（MVP 阶段）
    heavy_model_keywords = ["billion", "7b", "13b", "vit-huge", "vit-g", "sam2"]
    if any(kw in combined for kw in heavy_model_keywords):
        score -= 2.0

    # 维度 3：任务场景匹配（语义分割通用性）
    seg_keywords = ["semantic segmentation", "scene parsing", "dense prediction", "pixel-wise"]
    if any(kw in combined for kw in seg_keywords):
        score += 1.5

    # 维度 4：有开源代码加分
    if paper.get("open_source"):
        score += 1.0

    # 维度 4：有 mIoU 指标数据加分
    if paper.get("metric_miou", 0) > 0:
        score += 0.5

    return max(0.0, min(10.0, score))


# ============================================================
# 复现难度评估（6 维，0-12 分）
# ============================================================


def reproduction_difficulty_score(paper: dict) -> dict:
    """
    对论文进行 6 维复现难度评估。

    每个维度 0-2 分，总分 0-12，分数越高难度越大。

    Returns:
        {
            "total_score": int,
            "level": "low | medium | high",
            "dimensions": {...},
            "recommendation": str,
        }
    """
    description = (paper.get("description") or "").lower()
    title = (paper.get("title") or "").lower()
    open_source = paper.get("open_source", False)
    combined = title + " " + description

    dimensions = {}

    # 1. 架构透明度
    if any(kw in combined for kw in ["figure", "architecture", "detailed", "complete"]):
        dimensions["architecture_transparency"] = 0
    elif any(kw in combined for kw in ["proposed", "novel", "method"]):
        dimensions["architecture_transparency"] = 1
    else:
        dimensions["architecture_transparency"] = 2

    # 2. 训练细节完整度
    if any(kw in combined for kw in ["learning rate", "batch size", "epoch", "schedule"]):
        dimensions["training_details"] = 0
    elif any(kw in combined for kw in ["training", "optimizer", "loss"]):
        dimensions["training_details"] = 1
    else:
        dimensions["training_details"] = 2

    # 3. 损失函数描述
    if any(kw in combined for kw in ["equation", "formula", "loss ="]):
        dimensions["loss_description"] = 0
    elif "loss" in combined:
        dimensions["loss_description"] = 1
    else:
        dimensions["loss_description"] = 2

    # 4. 数据处理说明
    if any(kw in combined for kw in ["preprocessing", "augmentation", "pipeline"]):
        dimensions["data_processing"] = 0
    elif any(kw in combined for kw in ["data", "input"]):
        dimensions["data_processing"] = 1
    else:
        dimensions["data_processing"] = 2

    # 5. 对比实验（消融）充分性
    if any(kw in combined for kw in ["ablation", "ablative", "analysis"]):
        dimensions["ablation_study"] = 0
    elif any(kw in combined for kw in ["comparison", "baseline", "compared"]):
        dimensions["ablation_study"] = 1
    else:
        dimensions["ablation_study"] = 2

    # 6. 领域先验需求
    if any(kw in combined for kw in ["medical", "autonomous", "satellite", "domain specific"]):
        dimensions["domain_prior"] = 2
    elif any(kw in combined for kw in ["specialized", "customized"]):
        dimensions["domain_prior"] = 1
    else:
        dimensions["domain_prior"] = 0

    # 开源代码大幅降低难度
    if open_source:
        for k in dimensions:
            dimensions[k] = max(0, dimensions[k] - 1)

    total = sum(dimensions.values())

    if total <= 4:
        level = "low"
        recommendation = "可自动复现，直接进入迭代队列"
    elif total <= 8:
        level = "medium"
        recommendation = "建议人工审核后复现，关注训练细节"
    else:
        level = "high"
        recommendation = "MVP 阶段建议跳过，难度过高（可归档待后续处理）"

    return {
        "total_score": total,
        "level": level,
        "dimensions": dimensions,
        "recommendation": recommendation,
    }


# ============================================================
# 工具函数
# ============================================================


def _safe_get(
    url: str,
    params: Optional[dict] = None,
    max_retries: int = _MAX_RETRIES,
) -> Optional[requests.Response]:
    """带重试的 HTTP GET 请求"""
    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp
        except requests.exceptions.RequestException as e:
            if attempt < max_retries:
                wait = _RETRY_DELAY * (2 ** attempt)
                logger.debug("HTTP 请求失败（attempt=%d）：%s，%.1fs 后重试", attempt + 1, e, wait)
                time.sleep(wait)
            else:
                logger.warning("HTTP 请求最终失败：%s %s", url, e)
    return None
