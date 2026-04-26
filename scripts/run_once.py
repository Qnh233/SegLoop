"""
手动触发脚本：在不涉及任何 LLM 的情况下，串联工程流水线完成一次完整循环。

用途：
1. --init-baseline：初始化 v0.0 基线（需人工已跑通训练后调用，用于导入结果）
2. --run-version：手动为指定版本触发 评估→版本文档→git commit 流程
3. --test-tools：验证所有工具函数是否正常工作（不启动训练）

这是 Week 1 的验收脚本，跑通后即说明工程基座可用。
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# 确保项目根目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).parent.parent))

from segloop.core.config import settings
from segloop.core.state import GlobalStatePool, VersionRecord
from segloop.tools.metric_tools import ablation_table_gen, metric_parse
from segloop.tools.mmseg_tools import config_validate, env_health_check
from segloop.tools.version_tools import (
    config_diff,
    generate_version_readme,
    git_auto_commit,
    update_ablation_summary,
    version_snapshot,
)

console = Console()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


@click.group()
def cli():
    """SegLoop 手动流水线脚本"""
    pass


@cli.command()
@click.option("--dataset", default="ADE20K", help="数据集名称")
@click.option("--baseline-miou", required=True, type=float, help="基线 mIoU（人工跑通后填入）")
@click.option("--import-log", default=None, type=click.Path(), help="导入已有的 train.log 路径")
def init_baseline(dataset: str, baseline_miou: float, import_log: str | None):
    """
    初始化 v0.0 基线。

    前提：已人工跑通 mmseg 基线训练，将结果导入 SegLoop 状态池。
    """
    console.print(Panel("[bold green]初始化 v0.0 基线[/bold green]"))

    settings.ensure_dirs()

    # 创建 v0.0 目录结构
    version_snapshot("v0.0")

    # 导入已有的训练日志
    if import_log:
        src_log = Path(import_log)
        dst_log = settings.get_version_dir("v0.0") / "logs" / "train.log"
        dst_log.parent.mkdir(parents=True, exist_ok=True)
        dst_log.write_bytes(src_log.read_bytes())
        console.print(f"日志已导入：{dst_log}")

        # 解析指标
        metrics = metric_parse("v0.0")
        if metrics:
            actual_miou = metrics["miou"]
            console.print(f"解析到 mIoU：[bold]{actual_miou:.2f}[/bold]")
            baseline_miou = actual_miou
        else:
            console.print("[yellow]日志解析失败，使用手动填入的 mIoU[/yellow]")
            # 写入最小 metrics.json
            metrics = {"miou": baseline_miou, "per_class_iou": {}, "loss_curve": []}
            metrics_path = settings.get_version_dir("v0.0") / "logs" / "metrics.json"
            metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    else:
        # 无日志，直接写入基线指标占位
        metrics = {"miou": baseline_miou, "per_class_iou": {}, "loss_curve": []}
        metrics_path = settings.get_version_dir("v0.0") / "logs" / "metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 初始化全局状态池
    pool = GlobalStatePool.load(settings.state_pool_path)
    pool.dataset = dataset
    pool.baseline_miou = baseline_miou
    pool.best_miou = baseline_miou
    pool.best_version = "v0.0"
    pool.phase = "init"
    pool.add_version(VersionRecord(
        version="v0.0",
        miou=baseline_miou,
        status="success",
        hypothesis="人工基线（UperNet-R50）",
    ))
    pool.save(settings.state_pool_path)

    # git commit
    commit_hash = git_auto_commit("v0.0", "[SegLoop] v0.0: 初始化基线")
    hash_str = f"commit {commit_hash}" if commit_hash else "（非 git 仓库，跳过）"

    console.print(Panel(
        f"[green]✓ v0.0 基线初始化完成[/green]\n"
        f"  数据集：{dataset}\n"
        f"  baseline mIoU：{baseline_miou:.2f}\n"
        f"  状态池：{settings.state_pool_path}\n"
        f"  Git：{hash_str}",
        title="初始化完成"
    ))


@cli.command()
@click.argument("version")
@click.option("--hypothesis", default="手动触发", help="迭代假设描述")
@click.option("--base-version", default="v0.0", help="基础版本")
def run_version(version: str, hypothesis: str, base_version: str):
    """
    为指定版本触发 评估→版本文档→git commit 完整流程。

    要求：该版本的 config 和 train.log 已存在。
    """
    console.print(Panel(f"[bold blue]处理版本 {version}[/bold blue]"))

    pool = GlobalStatePool.load(settings.state_pool_path)

    # 解析指标
    console.print("正在解析训练指标...")
    metrics = metric_parse(version)
    if not metrics:
        console.print("[red]指标解析失败，请确认 train.log 存在且训练已完成[/red]")
        sys.exit(1)

    console.print(f"mIoU: [bold]{metrics['miou']:.2f}[/bold]")

    # 生成 config diff
    diff_path = config_diff(base_version, version)
    if diff_path:
        console.print(f"Config diff 已生成：{diff_path}")

    # 生成版本 README（结论部分占位，不调 LLM）
    readme_path = generate_version_readme(
        version=version,
        base_version=base_version,
        hypothesis=hypothesis,
        metrics=metrics,
        baseline_miou=pool.baseline_miou,
        best_miou=pool.best_miou,
        conclusion="（手动触发模式，结论由人工填写）",
    )
    console.print(f"README 已生成：{readme_path}")

    # 更新状态池
    pool.add_version(VersionRecord(
        version=version,
        miou=metrics["miou"],
        status="success",
        hypothesis=hypothesis,
        per_class_iou=metrics.get("per_class_iou", {}),
    ))
    pool.save(settings.state_pool_path)

    # 更新消融汇总表
    update_ablation_summary(version, metrics, hypothesis)

    # git commit
    commit_hash = git_auto_commit(version)
    hash_str = f"commit {commit_hash}" if commit_hash else "（非 git 仓库）"

    console.print(Panel(
        f"[green]✓ {version} 处理完成[/green]\n"
        f"  mIoU：{metrics['miou']:.2f}  (基线：{pool.baseline_miou:.2f})\n"
        f"  Git：{hash_str}",
        title="版本处理完成"
    ))


@cli.command()
def test_tools():
    """验证所有工具函数是否正常工作（不启动训练，不调用 LLM）"""
    console.print(Panel("[bold]工具函数验证[/bold]"))

    table = Table("工具", "状态", "详情")

    # 1. 配置读取
    try:
        assert settings.experiments_dir is not None
        table.add_row("config.py", "[green]OK[/green]", f"experiments_dir={settings.experiments_dir}")
    except Exception as e:
        table.add_row("config.py", "[red]FAIL[/red]", str(e))

    # 2. 状态池
    try:
        settings.ensure_dirs()
        pool = GlobalStatePool.load(settings.state_pool_path)
        table.add_row("state.py", "[green]OK[/green]", f"current_round={pool.current_round}")
    except Exception as e:
        table.add_row("state.py", "[red]FAIL[/red]", str(e))

    # 3. 版本目录创建
    try:
        test_version = "v_test_tmp"
        vdir = version_snapshot(test_version)
        assert vdir.exists()
        import shutil
        shutil.rmtree(vdir)
        table.add_row("version_tools.version_snapshot", "[green]OK[/green]", str(vdir))
    except Exception as e:
        table.add_row("version_tools.version_snapshot", "[red]FAIL[/red]", str(e))

    # 4. 指标解析（用示例日志）
    try:
        sample_log = _create_sample_log()
        metrics = _parse_sample_log(sample_log)
        assert metrics is not None and "miou" in metrics
        table.add_row("metric_tools.metric_parse", "[green]OK[/green]", f"mIoU={metrics['miou']}")
    except Exception as e:
        table.add_row("metric_tools.metric_parse", "[red]FAIL[/red]", str(e))

    # 5. mmseg 环境（可能失败，不影响验收）
    try:
        healthy, msg = env_health_check()
        if healthy:
            table.add_row("mmseg_tools.env_health_check", "[green]OK[/green]", msg[:80])
        else:
            table.add_row("mmseg_tools.env_health_check", "[yellow]SKIP（mmseg 未安装）[/yellow]", msg[:80])
    except Exception as e:
        table.add_row("mmseg_tools.env_health_check", "[yellow]跳过[/yellow]", str(e)[:80])

    console.print(table)
    console.print("\n[bold]验收标准：前 4 项全绿即为工程基座可用。[/bold]")


def _create_sample_log() -> Path:
    """创建一个最小示例日志文件用于测试"""
    sample_content = (
        "01/01 12:00:00 - mmengine - INFO - "
        "Epoch(train) [1][100/500]  loss: 1.234\n"
        "01/01 12:00:00 - mmengine - INFO - "
        "Epoch(val) [1][312/312]  aAcc: 80.00  mIoU: 40.50  mAcc: 52.10\n"
        "+------------------+-------+-------+\n"
        "| Class            | IoU   | Acc   |\n"
        "+------------------+-------+-------+\n"
        "| wall             | 48.74 | 64.36 |\n"
        "| building         | 75.12 | 88.45 |\n"
        "+------------------+-------+-------+\n"
    )
    tmp_version = "v_test_log_tmp"
    logs_dir = settings.get_version_dir(tmp_version) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "train.log"
    log_path.write_text(sample_content, encoding="utf-8")
    return log_path


def _parse_sample_log(log_path: Path) -> dict | None:
    """解析示例日志，测试完成后清理"""
    import shutil
    version = log_path.parent.parent.name
    result = metric_parse(version)
    shutil.rmtree(settings.get_version_dir(version), ignore_errors=True)
    return result


if __name__ == "__main__":
    cli()
