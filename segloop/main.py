"""
SegLoop CLI 入口。

提供三个主命令：
- run:    启动自动化迭代闭环
- review: 人工复盘（填写复盘卡、确认成功规律）
- status: 查看当前实验状态
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from segloop.core.config import settings
from segloop.core.llm import get_token_stats, reset_token_stats
from segloop.core.state import GlobalStatePool

logger = logging.getLogger(__name__)
console = Console()


@click.group()
@click.option("--debug", is_flag=True, help="启用 DEBUG 日志")
def cli(debug: bool):
    """SegLoop-MVP：语义分割多智能体科研闭环系统"""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


# ============================================================
# run 命令：启动自动化闭环
# ============================================================


@cli.command()
@click.option("--dataset", default="ADE20K", show_default=True, help="数据集名称")
@click.option("--target-miou", default=0.0, type=float, help="目标 mIoU（0 表示不设目标，跑满 max-rounds）")
@click.option("--max-rounds", default=None, type=int, help="最大迭代轮次（默认读取 .env 配置）")
@click.option("--thread-id", default="segloop-main", help="LangGraph 线程 ID（用于恢复中断的运行）")
def run(dataset: str, target_miou: float, max_rounds: int | None, thread_id: str):
    """启动自动化迭代闭环"""
    from langgraph.types import Command

    from segloop.core.graph import build_initial_state, create_graph
    from segloop.ui.review_cli import handle_human_review_interrupt

    settings.ensure_dirs()
    effective_max_rounds = max_rounds or settings.max_rounds

    console.print(Panel(
        f"[bold green]SegLoop 启动[/bold green]\n"
        f"  数据集：{dataset}\n"
        f"  目标 mIoU：{'不限' if target_miou == 0 else target_miou}\n"
        f"  最大轮次：{effective_max_rounds}",
        title="SegLoop-MVP"
    ))

    graph = create_graph()
    run_config = {"configurable": {"thread_id": thread_id}}

    initial_state = build_initial_state(
        dataset=dataset,
        target_miou=target_miou,
        max_rounds=effective_max_rounds,
    )

    reset_token_stats()
    resume_value = None  # 首次运行为 None，恢复时传入人工响应

    while True:
        try:
            if resume_value is None:
                # 首次运行或正常继续
                result = graph.invoke(initial_state, run_config)
            else:
                # 恢复 interrupt（人工介入后继续）
                result = graph.invoke(Command(resume=resume_value), run_config)

            if result is None:
                console.print("[green]✓ 迭代循环正常结束[/green]")
                break

            # 检查图是否因 interrupt 暂停
            graph_state = graph.get_state(run_config)
            if graph_state.next:
                # 图还有下一步，检查是否有 interrupt
                interrupts = []
                for task in graph_state.tasks:
                    if hasattr(task, "interrupts") and task.interrupts:
                        interrupts.extend(task.interrupts)

                if interrupts:
                    # 处理人工介入
                    resume_value = handle_human_review_interrupt(interrupts[0])
                    initial_state = None  # 后续轮次用 None（从 checkpoint 恢复）
                    continue

            # 正常完成
            _print_run_summary(result)
            break

        except KeyboardInterrupt:
            console.print("\n[yellow]用户中断。运行状态已保存，可通过相同 thread-id 恢复。[/yellow]")
            console.print(f"  恢复命令：segloop run --thread-id {thread_id}")
            break
        except Exception as e:
            logger.error("图执行异常：%s", e, exc_info=True)
            console.print(f"[red]执行异常：{e}[/red]")
            break

    # 显示 token 统计
    stats = get_token_stats()
    console.print(
        f"\n[dim]Token 统计：prompt={stats['prompt_tokens']}，"
        f"completion={stats['completion_tokens']}，"
        f"调用次数={stats['calls']}[/dim]"
    )


# ============================================================
# review 命令：人工复盘
# ============================================================


@cli.command()
@click.option("--version", default=None, help="要复盘的版本号（如 v2.1）")
@click.option("--success", default=None, help="要确认成功规律的版本号")
def review(version: str | None, success: str | None):
    """人工复盘：填写复盘卡或确认成功规律"""
    from segloop.ui.review_cli import run_failure_review, run_success_review

    if version:
        run_failure_review(version)
    elif success:
        run_success_review(success)
    else:
        # 自动检查是否有待复盘项
        pool = GlobalStatePool.load(settings.state_pool_path)
        pending = [r for r in pool.pending_human_review if not r.resolved]
        if pending:
            console.print(f"[yellow]发现 {len(pending)} 个待处理的人工介入请求：[/yellow]")
            for req in pending:
                console.print(f"  - {req.request_id}: {req.reason}")
        else:
            console.print("[green]无待处理的人工介入请求[/green]")


# ============================================================
# status 命令：查看当前状态
# ============================================================


@cli.command()
def status():
    """查看当前实验状态"""
    pool = GlobalStatePool.load(settings.state_pool_path)

    console.print(Panel(
        f"[bold]系统状态：{pool.phase}[/bold]\n"
        f"  数据集：{pool.dataset}\n"
        f"  当前轮次：{pool.current_round}\n"
        f"  基线 mIoU：{pool.baseline_miou:.2f}\n"
        f"  最优 mIoU：{pool.best_miou:.2f}（{pool.best_version}）\n"
        f"  目标 mIoU：{pool.target_miou:.2f}\n"
        f"  最大轮次：{pool.max_rounds}",
        title="SegLoop 状态"
    ))

    if pool.versions:
        table = Table("版本", "mIoU", "状态", "假设摘要")
        for v in reversed(pool.versions[-10:]):  # 显示最近 10 个版本
            status_color = "green" if v.status == "success" else "red" if v.status == "failed" else "yellow"
            table.add_row(
                v.version,
                f"{v.miou:.2f}",
                f"[{status_color}]{v.status}[/{status_color}]",
                v.hypothesis[:50] + ("..." if len(v.hypothesis) > 50 else ""),
            )
        console.print(table)

    pending = [r for r in pool.pending_human_review if not r.resolved]
    if pending:
        console.print(f"\n[yellow]⚠ 有 {len(pending)} 个待处理的人工介入请求，运行 `segloop review` 处理[/yellow]")


def _print_run_summary(result: dict):
    """打印本次运行的汇总信息"""
    pool = GlobalStatePool.load(settings.state_pool_path)
    console.print(Panel(
        f"[green]✓ 迭代完成[/green]\n"
        f"  最优版本：{pool.best_version}（mIoU={pool.best_miou:.2f}）\n"
        f"  共完成轮次：{pool.current_round}\n"
        f"  消融汇总：{settings.experiments_dir / 'ablation_summary.md'}",
        title="运行汇总"
    ))


if __name__ == "__main__":
    cli()
