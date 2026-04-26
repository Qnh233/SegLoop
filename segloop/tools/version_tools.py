"""
版本管理工具集。

负责：
- 创建版本目录结构（experiments/vX.Y/）
- 生成 config diff patch 文件
- 自动 git commit（每个版本对应一次 commit）
- 生成 ablation_summary.md（消融对比汇总表，自动维护）
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

import git

from segloop.core.config import settings


# ============================================================
# 目录结构创建
# ============================================================


def version_snapshot(version: str) -> Path:
    """
    创建版本目录结构，返回版本根目录路径。

    目录结构：
        experiments/vX.Y/
        ├── config/            # mmseg config 文件
        ├── src_patches/       # 源码级 patch 文件（module_patch 使用）
        ├── logs/              # 训练日志
        ├── vis/               # 按需生成的可视化图片
        └── README.md          # 自动生成的版本文档（占位）
    """
    version_dir = settings.get_version_dir(version)
    for sub in ["config", "src_patches", "logs", "vis"]:
        (version_dir / sub).mkdir(parents=True, exist_ok=True)

    readme_path = version_dir / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            f"# {version} 实验报告\n\n> 自动生成占位，等待本轮训练完成后更新。\n",
            encoding="utf-8",
        )
    return version_dir


# ============================================================
# Config Diff
# ============================================================


def config_diff(
    base_version: str,
    new_version: str,
) -> Optional[Path]:
    """
    比较两个版本的 mmseg config，生成 unified diff patch 文件。

    Args:
        base_version: 基础版本号，如 v0.0
        new_version:  新版本号，如 v1.0

    Returns:
        patch 文件路径（experiments/vX.Y/config/diff_from_vA.B.patch），
        若任一 config 不存在则返回 None。
    """
    base_config = settings.get_version_dir(base_version) / "config" / "segmentor.py"
    new_config = settings.get_version_dir(new_version) / "config" / "segmentor.py"

    if not base_config.exists() or not new_config.exists():
        return None

    result = subprocess.run(
        ["diff", "-u", str(base_config), str(new_config)],
        capture_output=True,
        text=True,
    )
    patch_content = result.stdout  # diff 返回 0（无差异）或 1（有差异）均有效

    patch_path = (
        settings.get_version_dir(new_version)
        / "config"
        / f"diff_from_{base_version}.patch"
    )
    patch_path.write_text(patch_content, encoding="utf-8")
    return patch_path


# ============================================================
# Git 自动 Commit
# ============================================================


def git_auto_commit(version: str, message: str = "") -> Optional[str]:
    """
    对 experiments/ 目录进行 git add + commit。

    Args:
        version: 版本号（用于构造默认 commit 消息）
        message: 自定义 commit 消息，空则使用默认

    Returns:
        commit hash（前 8 位），失败则返回 None
    """
    try:
        repo = git.Repo(search_parent_directories=True)
    except git.InvalidGitRepositoryError:
        # 非 git 仓库，跳过 commit（不影响主流程）
        return None

    version_dir = settings.get_version_dir(version)
    try:
        repo.index.add([str(version_dir.relative_to(Path(repo.working_dir)))])
    except Exception:
        # 路径问题时降级为 add all
        repo.git.add(str(version_dir))

    commit_msg = message or f"[SegLoop] {version}: auto commit @ {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    try:
        commit = repo.index.commit(commit_msg)
        return commit.hexsha[:8]
    except Exception:
        return None


# ============================================================
# 版本 README 自动生成（模板填充，仅结论部分调 LLM）
# ============================================================


def generate_version_readme(
    version: str,
    base_version: str,
    hypothesis: str,
    metrics: dict,
    baseline_miou: float,
    best_miou: float,
    conclusion: str,
    debug_notes: str = "无",
    failure_warnings: Optional[list[str]] = None,
) -> Path:
    """
    根据模板生成版本 README.md，90% 内容从结构化数据填充。

    Args:
        version:          当前版本号
        base_version:     继承自哪个基础版本
        hypothesis:       迭代假设描述
        metrics:          评估指标字典 {miou, per_class_iou, ...}
        baseline_miou:    v0.0 基线 mIoU
        best_miou:        历史最优 mIoU
        conclusion:       大模型生成的一句结论
        debug_notes:      Debug Agent 记录
        failure_warnings: 从失败库检索到的相关历史坑

    Returns:
        README.md 文件路径
    """
    miou = metrics.get("miou", 0.0)
    per_class = metrics.get("per_class_iou", {})

    # 排序找出 Top5 提升和 Bottom5 下降的类别（相比基线）
    baseline_per_class = _load_baseline_per_class()
    improvements = []
    degradations = []
    for cls, iou in per_class.items():
        delta = iou - baseline_per_class.get(cls, iou)
        if delta > 0:
            improvements.append((cls, iou, delta))
        elif delta < 0:
            degradations.append((cls, iou, delta))
    improvements.sort(key=lambda x: x[2], reverse=True)
    degradations.sort(key=lambda x: x[2])

    top5_improved = "\n".join(
        f"| {c} | {i:.2f} | +{d:.2f} |" for c, i, d in improvements[:5]
    ) or "暂无数据"
    bottom5_degraded = "\n".join(
        f"| {c} | {i:.2f} | {d:.2f} |" for c, i, d in degradations[:5]
    ) or "暂无数据"

    warnings_text = (
        "\n".join(f"- {w}" for w in failure_warnings)
        if failure_warnings
        else "无相关历史坑"
    )

    # 读取 config diff 内容
    patch_path = (
        settings.get_version_dir(version) / "config" / f"diff_from_{base_version}.patch"
    )
    diff_summary = patch_path.read_text(encoding="utf-8") if patch_path.exists() else "暂无 diff"

    readme_content = f"""# {version} 实验报告

## 核心变更
- 相比 {base_version}：
```diff
{diff_summary[:2000]}{"..." if len(diff_summary) > 2000 else ""}
```

## 实验动机
{hypothesis}

## 核心指标
| 指标 | 本版本 | 基线 v0.0 | 历史最优 |
|------|--------|-----------|---------|
| mIoU | {miou:.2f} | {baseline_miou:.2f} | {best_miou:.2f} |

## 各类别 IoU（Top5 提升 & Bottom5 下降，对比 v0.0 基线）

**提升最多的类别：**
| 类别 | IoU | 变化 |
|------|-----|------|
{top5_improved}

**下降最多的类别：**
| 类别 | IoU | 变化 |
|------|-----|------|
{bottom5_degraded}

## 核心结论
{conclusion}

## 失败/异常记录
{debug_notes}

## 关联失败经验（历史坑预警）
{warnings_text}

## 状态
- [ ] 成功  - [ ] 失败  - [ ] 进行中

---
*SegLoop 自动生成 @ {datetime.now().strftime('%Y-%m-%d %H:%M')}*
"""

    readme_path = settings.get_version_dir(version) / "README.md"
    readme_path.write_text(readme_content, encoding="utf-8")
    return readme_path


def _load_baseline_per_class() -> dict[str, float]:
    """加载 v0.0 基线的各类别 IoU（用于计算增量）"""
    metrics_path = settings.get_version_dir("v0.0") / "logs" / "metrics.json"
    if not metrics_path.exists():
        return {}
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return data.get("per_class_iou", {})
    except Exception:
        return {}


# ============================================================
# 消融汇总表（ablation_summary.md）
# ============================================================


def update_ablation_summary(version: str, metrics: dict, hypothesis: str) -> Path:
    """
    将当前版本追加到 ablation_summary.md 表格。

    表格格式：
        | 版本  | mIoU   | 假设摘要      | 时间         |
    """
    summary_path = settings.experiments_dir / "ablation_summary.md"

    miou = metrics.get("miou", 0.0)
    hypothesis_short = hypothesis[:60] + ("..." if len(hypothesis) > 60 else "")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    new_row = f"| {version} | {miou:.2f} | {hypothesis_short} | {timestamp} |\n"

    if not summary_path.exists():
        header = (
            "# SegLoop 消融实验汇总\n\n"
            "| 版本 | mIoU | 假设摘要 | 时间 |\n"
            "|------|------|---------|------|\n"
        )
        summary_path.write_text(header + new_row, encoding="utf-8")
    else:
        with summary_path.open("a", encoding="utf-8") as f:
            f.write(new_row)

    return summary_path
