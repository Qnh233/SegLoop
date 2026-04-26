"""
指标解析工具集。

负责：
- 从 mmseg/mmengine 训练日志中解析结构化指标（metric_parse）
- 生成按需可视化（vis_gen，token 零消耗：图片本地保存，只传路径）
- 消融对比表格生成（ablation_table_gen）
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Optional

from segloop.core.config import settings

logger = logging.getLogger(__name__)

_METRICS_FILENAME = "metrics.json"


# ============================================================
# 指标解析
# ============================================================

# mmengine 典型验证输出行（mmseg3 格式）：
# 01/01 12:00:00 - mmengine - INFO - Epoch(val) [80][312/312]  aAcc: 82.56  mIoU: 42.31  mAcc: 55.12
# 或 Iter(val) 格式（iter-based 训练）
_VAL_METRIC_PATTERN = re.compile(
    r"(?:Epoch|Iter)\(val\).*?mIoU:\s*([\d.]+).*?mAcc:\s*([\d.]+)",
    re.IGNORECASE,
)
_AACC_PATTERN = re.compile(r"aAcc:\s*([\d.]+)", re.IGNORECASE)

# 每类别 IoU 表格格式（mmengine 输出的 table 行）：
# | wall             | 48.74 | 64.36 |
_CLASS_IOU_PATTERN = re.compile(r"\|\s*(.+?)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|")

# 训练 loss 行：
# Epoch(train) [1][100/500]  loss: 1.234  ...
_TRAIN_LOSS_PATTERN = re.compile(
    r"Epoch\(train\)\s*\[(\d+)\]\[(\d+)/(\d+)\].*?loss:\s*([\d.]+)",
    re.IGNORECASE,
)


def metric_parse(version: str) -> Optional[dict]:
    """
    解析指定版本的 train.log，返回结构化指标字典。

    Returns:
        {
            "miou": float,
            "aacc": float,
            "macc": float,
            "per_class_iou": {"class_name": iou_float, ...},
            "loss_curve": [{"epoch": int, "iter": int, "loss": float}, ...],
            "weak_classes": [str, ...],     # mIoU 最低的 5 个类别
            "improved_classes": [str, ...], # 相比基线提升的类别
            "degraded_classes": [str, ...], # 相比基线下降的类别
        }
        None 表示解析失败。
    """
    log_path = settings.get_version_dir(version) / "logs" / "train.log"
    if not log_path.exists():
        logger.warning("日志文件不存在：%s", log_path)
        return None

    content = log_path.read_text(encoding="utf-8", errors="replace")

    # --- 解析最终验证指标（取最后一次出现）---
    val_matches = list(_VAL_METRIC_PATTERN.finditer(content))
    if not val_matches:
        logger.warning("未找到验证指标，日志可能未完成：%s", log_path)
        return None

    last_val = val_matches[-1]
    miou = float(last_val.group(1))
    macc = float(last_val.group(2))

    aacc_match = _AACC_PATTERN.search(last_val.group(0))
    aacc = float(aacc_match.group(1)) if aacc_match else 0.0

    # --- 解析各类别 IoU ---
    # 策略：扫描全文所有 "| ClassName | float | float |" 行，后出现的值覆盖前值
    # （最后一次验证轮的结果会覆盖早期轮次，确保使用最终 epoch 的数据）
    per_class_iou: dict[str, float] = {}
    for row_match in _CLASS_IOU_PATTERN.finditer(content):
        class_name = row_match.group(1).strip()
        iou_val = float(row_match.group(2))
        if class_name and class_name not in ("Class", "---", "IoU"):
            per_class_iou[class_name] = iou_val

    # --- 解析训练 loss 曲线 ---
    loss_curve = []
    for m in _TRAIN_LOSS_PATTERN.finditer(content):
        loss_curve.append({
            "epoch": int(m.group(1)),
            "iter": int(m.group(2)),
            "loss": float(m.group(4)),
        })
    # 降采样至最多 200 个点，避免数据量过大
    if len(loss_curve) > 200:
        step = len(loss_curve) // 200
        loss_curve = loss_curve[::step]

    # --- 计算弱类别 ---
    weak_classes = sorted(per_class_iou, key=lambda c: per_class_iou[c])[:5]

    # --- 与基线比较 ---
    baseline_per_class = _load_baseline_per_class()
    improved = []
    degraded = []
    for cls, iou in per_class_iou.items():
        baseline_iou = baseline_per_class.get(cls, iou)
        if iou > baseline_iou + 0.1:
            improved.append(cls)
        elif iou < baseline_iou - 0.1:
            degraded.append(cls)

    metrics = {
        "miou": miou,
        "aacc": aacc,
        "macc": macc,
        "per_class_iou": per_class_iou,
        "loss_curve": loss_curve,
        "weak_classes": weak_classes,
        "improved_classes": improved[:10],
        "degraded_classes": degraded[:10],
    }

    # 持久化到 metrics.json（供前端直接渲染曲线，不经过大模型）
    metrics_path = settings.get_version_dir(version) / "logs" / _METRICS_FILENAME
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    return metrics


def _load_baseline_per_class() -> dict[str, float]:
    """加载 v0.0 基线的各类别 IoU"""
    metrics_path = settings.get_version_dir("v0.0") / "logs" / _METRICS_FILENAME
    if not metrics_path.exists():
        return {}
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return data.get("per_class_iou", {})
    except Exception:
        return {}


# ============================================================
# 按需可视化（token 零消耗）
# ============================================================


def vis_gen(
    version: str,
    weak_classes: list[str],
    n_images: int = 3,
) -> list[str]:
    """
    为最差 N 个类别生成预测可视化图片，图片本地保存，返回路径列表。

    策略：
    - 从验证集随机抽取 n_images 张图片进行推理
    - 使用 mmseg test.py 的 --show-dir 选项
    - Agent 间只传递路径 + 文字摘要，不传图片 base64（token 零消耗）

    Args:
        version:      当前版本号
        weak_classes: 弱类别列表（最差的 N 个类别）
        n_images:     生成可视化的图片数量

    Returns:
        生成的图片路径列表
    """
    vis_dir = settings.get_version_dir(version) / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # weak_classes 用于后续扩展：按类别过滤验证图片（目前生成全量可视化）
    # 未来可根据 weak_classes 在验证集中找包含该类别的图片进行精准可视化
    logger.info("vis_gen：弱类别=%s", weak_classes)

    # 找到最新的 checkpoint
    checkpoint = _find_latest_checkpoint(version)
    config_path = settings.get_version_dir(version) / "config" / "segmentor.py"

    if not checkpoint or not config_path.exists():
        logger.warning("vis_gen：找不到 checkpoint 或 config，跳过可视化。version=%s", version)
        return []

    cmd = settings.get_train_command(version, f"{version}/config/segmentor.py")
    # 替换 train.py 为 test.py 并添加可视化参数
    cmd = [c.replace("train.py", "test.py") for c in cmd]
    cmd += [str(checkpoint), "--show-dir", str(vis_dir), "--show-score-thr", "0.3"]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            logger.warning("vis_gen 失败：%s", result.stderr[:200])
            return []
    except Exception as e:
        logger.warning("vis_gen 异常：%s", e)
        return []

    # 收集生成的图片路径
    image_paths = sorted(vis_dir.glob("*.png")) + sorted(vis_dir.glob("*.jpg"))
    return [str(p) for p in image_paths[:n_images]]


def _find_latest_checkpoint(version: str) -> Optional[Path]:
    """在版本目录中找到最新的 .pth checkpoint 文件"""
    version_dir = settings.get_version_dir(version)
    checkpoints = sorted(version_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    return checkpoints[-1] if checkpoints else None


# ============================================================
# 消融对比表格生成
# ============================================================


def ablation_table_gen(versions: list[str]) -> str:
    """
    从多个版本的 metrics.json 生成 Markdown 消融对比表格。

    Args:
        versions: 版本号列表，如 ["v0.0", "v1.0", "v2.0", "v2.1"]

    Returns:
        Markdown 格式的对比表格字符串
    """
    rows = []
    for ver in versions:
        metrics_path = settings.get_version_dir(ver) / "logs" / _METRICS_FILENAME
        if not metrics_path.exists():
            continue
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            miou = data.get("miou", "N/A")
            aacc = data.get("aacc", "N/A")
            miou_str = f"{miou:.2f}" if isinstance(miou, float) else str(miou)
            aacc_str = f"{aacc:.2f}" if isinstance(aacc, float) else str(aacc)
            rows.append(f"| {ver} | {miou_str} | {aacc_str} |")
        except Exception:
            rows.append(f"| {ver} | ERROR | ERROR |")

    header = "| 版本 | mIoU | aAcc |\n|------|------|------|\n"
    return header + "\n".join(rows)
