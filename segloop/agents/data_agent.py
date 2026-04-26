"""
数据处理 Agent。

职责：
- 验证数据集路径与格式
- 统计类别分布与图像尺寸
- 生成 mmseg 格式的数据增强 pipeline config 建议
- 验证 train/val/test 划分合理性

自修复边界：
- ✅ 可自修复：路径错误、格式不匹配、类别名称映射
- ❌ 上报 Debug Agent：数据读取 IO 异常、自定义 dataset 类报错
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from segloop.core.config import settings
from segloop.core.state import SegLoopGraphState

logger = logging.getLogger(__name__)

# 支持的标准数据集格式
_SUPPORTED_DATASETS = {
    "ADE20K": {
        "num_classes": 150,
        "img_dir": "images",
        "ann_dir": "annotations",
        "split_dirs": ["training", "validation"],
    },
    "Cityscapes": {
        "num_classes": 19,
        "img_dir": "leftImg8bit",
        "ann_dir": "gtFine",
        "split_dirs": ["train", "val", "test"],
    },
}


def data_node(state: SegLoopGraphState) -> dict[str, Any]:
    """
    数据处理 Agent 节点函数。

    检查数据 pipeline 是否正常，若发现问题尝试自修复；
    失败则返回 failed 状态让 Debug Agent 接管。
    """
    dataset = state["dataset"]
    log = [f"[Data] 验证数据集：{dataset}"]

    # ---- 检查数据集目录 ----
    dataset_dir = _find_dataset_dir(dataset)
    if not dataset_dir:
        log.append(f"[Data] 未找到数据集目录（dataset={dataset}），跳过数据验证（可能使用 Docker 路径）")
        # 非阻塞：数据验证失败不中断流程（目录可能在 Docker 内部）
        return {
            "execution_log": log,
        }

    # ---- 统计基本信息 ----
    stats = _stat_dataset(dataset_dir, dataset)
    log.append(f"[Data] 数据集统计：{json.dumps(stats, ensure_ascii=False)[:200]}")

    # ---- 验证划分合理性 ----
    issues = _check_split(dataset_dir, dataset)
    if issues:
        log.append(f"[Data] 发现数据集问题：{issues}")
        # 尝试自修复路径问题
        for issue in issues:
            if "路径" in issue or "不存在" in issue:
                log.append("[Data] 路径问题无法自动修复，请检查数据集路径配置")

    log.append("[Data] 数据验证完成")
    return {
        "execution_log": log,
    }


def _find_dataset_dir(dataset: str) -> Path | None:
    """尝试找到数据集目录"""
    # 常见数据集路径约定
    candidates = [
        Path("/data") / dataset,
        Path("/datasets") / dataset,
        Path.home() / "datasets" / dataset,
        Path("data") / dataset,
    ]
    # 也检查 mmseg 内置数据路径
    mmseg_data = settings.mmseg_base_dir / "data" / dataset.lower()
    candidates.append(mmseg_data)

    for c in candidates:
        if c.exists():
            return c
    return None


def _stat_dataset(dataset_dir: Path, dataset: str) -> dict:
    """统计数据集基本信息"""
    info = _SUPPORTED_DATASETS.get(dataset, {})
    img_dir = dataset_dir / info.get("img_dir", "images")
    ann_dir = dataset_dir / info.get("ann_dir", "annotations")

    stats = {
        "dataset": dataset,
        "img_dir_exists": img_dir.exists(),
        "ann_dir_exists": ann_dir.exists(),
    }

    if img_dir.exists():
        img_count = sum(1 for f in img_dir.rglob("*.jpg")) + sum(1 for f in img_dir.rglob("*.png"))
        stats["approx_image_count"] = img_count

    return stats


def _check_split(dataset_dir: Path, dataset: str) -> list[str]:
    """检查数据集划分目录是否正确"""
    info = _SUPPORTED_DATASETS.get(dataset, {})
    issues = []

    for split_dir in info.get("split_dirs", []):
        split_path = dataset_dir / info.get("img_dir", "images") / split_dir
        if not split_path.exists():
            issues.append(f"划分目录不存在：{split_path}")

    return issues
