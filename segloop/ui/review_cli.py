"""
复盘卡 CLI 界面。

提供两个交互式工作流：
1. run_failure_review(version)：失败实验复盘（填写复盘卡，根因+修复+可泛化规则）
2. run_success_review(version)：成功实验确认（确认候选规律是否入库）
3. handle_human_review_interrupt(interrupt_data)：处理 LangGraph interrupt 节点的人工响应

设计原则：
- 复盘卡必填项（root_cause, fix_method）才能触发经验写入
- 所有经验写入都经过人工确认，AI 不能自动入库
- 界面简洁，减少认知负担
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from segloop.core.config import settings
from segloop.core.state import GlobalStatePool
from segloop.memory.experience_db import failure_db, success_db

logger = logging.getLogger(__name__)
console = Console()


# ============================================================
# 失败复盘卡
# ============================================================


def run_failure_review(version: str) -> None:
    """
    交互式复盘卡填写界面。

    流程：
    1. 展示失败快照（错误信息、debug 历史）
    2. 用户填写根本原因、修复方式、可泛化规则
    3. 确认后写入失败经验库
    """
    snapshot_path = settings.get_version_dir(version) / "failure_snapshot.json"

    if not snapshot_path.exists():
        console.print(f"[yellow]未找到 {version} 的失败快照，请确认版本号是否正确[/yellow]")
        return

    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

    console.print(Panel(
        f"[bold red]失败复盘：{version}[/bold red]\n\n"
        f"错误类型：{snapshot.get('error_type', '未知')}\n"
        f"错误摘要：{(snapshot.get('error_message') or '')[:200]}\n"
        f"触发配置：{snapshot.get('train_config_path', '未知')}",
        title="失败快照"
    ))

    # 展示 debug 历史
    debug_history = snapshot.get("debug_history", [])
    if debug_history:
        table = Table("重试次数", "操作", "错误摘要")
        for entry in debug_history:
            table.add_row(
                str(entry.get("retry", "?")),
                entry.get("action", "?"),
                entry.get("error_summary", "")[:60],
            )
        console.print(table)

    console.print("\n[bold]请填写复盘卡（必填项用 * 标注）[/bold]")

    # 必填项
    root_cause = Prompt.ask("[red]*[/red] 根本原因（必填）")
    if not root_cause.strip():
        console.print("[red]根本原因不能为空，复盘卡未保存[/red]")
        return

    fix_method = Prompt.ask("[red]*[/red] 正确修复方式（必填）")
    if not fix_method.strip():
        console.print("[red]修复方式不能为空，复盘卡未保存[/red]")
        return

    # 选填项
    generalizable_rule = Prompt.ask(
        "可泛化规则（选填，如：'Swin-L + 分辨率≥640 + 单卡<24G 必须梯度累积'）",
        default="",
    )
    applicable_condition = Prompt.ask(
        "适用条件（选填，如：'单卡显存 < 24G'）",
        default="",
    )

    # 确认写入
    console.print("\n[bold]复盘卡内容确认：[/bold]")
    console.print(f"  根本原因：{root_cause}")
    console.print(f"  修复方式：{fix_method}")
    if generalizable_rule:
        console.print(f"  可泛化规则：{generalizable_rule}")

    if not Confirm.ask("确认写入失败经验库？"):
        console.print("[yellow]已取消[/yellow]")
        return

    try:
        entry_id = failure_db.add_failure(
            version=version,
            error_type=snapshot.get("error_type", "unknown"),
            root_cause=root_cause,
            fix_method=fix_method,
            generalizable_rule=generalizable_rule,
            applicable_condition=applicable_condition,
            trigger_config=snapshot.get("train_config_path", ""),
            confirmed_by_human=True,
        )

        # 保存完整复盘卡到版本目录
        card = {
            "version": version,
            "error_type": snapshot.get("error_type"),
            "root_cause": root_cause,
            "fix_method": fix_method,
            "generalizable_rule": generalizable_rule,
            "applicable_condition": applicable_condition,
            "confirmed_by_human": True,
        }
        card_path = settings.get_version_dir(version) / "failure_card.json"
        card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")

        # 标记复盘完成
        pool = GlobalStatePool.load(settings.state_pool_path)
        pending = [r for r in pool.pending_human_review if not r.resolved]
        for req in pending:
            if version in req.context.get("version", ""):
                req.resolved = True
                req.response = f"复盘卡已填写：{root_cause[:50]}"
        pool.save(settings.state_pool_path)

        console.print(f"\n[green]✓ 失败经验已写入库（ID：{entry_id}）[/green]")
        console.print(f"  复盘卡已保存至：{card_path}")

    except Exception as e:
        console.print(f"[red]写入失败：{e}[/red]")


# ============================================================
# 成功规律确认
# ============================================================


def run_success_review(version: str) -> None:
    """
    成功候选规律确认界面。

    展示系统自动提取的候选规律，用户选择是否入库（可修改后入库）。
    """
    pending_path = settings.experiments_dir / "pending_confirmations" / f"success_{version}.json"

    if not pending_path.exists():
        console.print(f"[yellow]未找到 {version} 的成功候选规律[/yellow]")
        return

    candidate = json.loads(pending_path.read_text(encoding="utf-8"))

    console.print(Panel(
        f"[bold green]成功规律候选：{version}[/bold green]\n\n"
        f"发现：{candidate.get('finding', '')}\n"
        f"mIoU 增量：+{candidate.get('delta_miou', 0):.2f}\n"
        f"实验条件：{json.dumps(candidate.get('condition', {}), ensure_ascii=False)}\n"
        f"备注：{candidate.get('note', '')}",
        title="候选规律"
    ))

    choice = Prompt.ask(
        "选择操作",
        choices=["1", "2", "3"],
        default="1",
    )
    # 显示选项
    console.print("  1 = 确认入库  2 = 修改后入库  3 = 忽略（可能是偶然）")
    choice = Prompt.ask("选择操作 [1/2/3]", default="1")

    if choice == "3":
        console.print("[yellow]已忽略，不写入经验库[/yellow]")
        pending_path.unlink(missing_ok=True)
        return

    finding = candidate.get("finding", "")
    note = candidate.get("note", "")

    if choice == "2":
        finding = Prompt.ask("修改发现描述", default=finding)
        note = Prompt.ask("补充备注（适用范围等）", default=note)

    if not Confirm.ask(f"确认写入成功经验库？（finding：{finding[:50]}）"):
        console.print("[yellow]已取消[/yellow]")
        return

    try:
        entry_id = success_db.add_success(
            version=version,
            condition=candidate.get("condition", {}),
            finding=finding,
            delta_miou=candidate.get("delta_miou", 0.0),
            note=note,
            confirmed_by_human=True,
        )
        pending_path.unlink(missing_ok=True)
        console.print(f"\n[green]✓ 成功经验已写入库（ID：{entry_id}）[/green]")

    except Exception as e:
        console.print(f"[red]写入失败：{e}[/red]")


# ============================================================
# LangGraph interrupt 节点处理
# ============================================================


def handle_human_review_interrupt(interrupt_data) -> str:
    """
    处理 LangGraph interrupt 节点的人工介入请求。

    Args:
        interrupt_data: LangGraph interrupt() 传递的上下文数据

    Returns:
        人工响应字符串（用于 graph.invoke(Command(resume=response))）
    """
    # interrupt_data 可能是 Interrupt 对象，提取 value
    if hasattr(interrupt_data, "value"):
        context = interrupt_data.value
    else:
        context = interrupt_data

    if isinstance(context, dict):
        reason = context.get("reason", "需要人工决策")
        version = context.get("version", "未知版本")
        error_type = context.get("error_type", "")
        hypothesis = context.get("hypothesis", {})
    else:
        reason = str(context)
        version = "未知"
        error_type = ""
        hypothesis = {}

    console.print(Panel(
        f"[bold yellow]⚠ 需要人工介入[/bold yellow]\n\n"
        f"原因：{reason}\n"
        f"版本：{version}\n"
        f"错误类型：{error_type or '无'}\n"
        f"当前假设：{hypothesis.get('description', '无') if isinstance(hypothesis, dict) else str(hypothesis)[:100]}",
        title="人工介入请求"
    ))

    console.print("\n可选操作：")
    console.print("  [bold]retry[/bold]  - 重新尝试当前版本的训练")
    console.print("  [bold]skip[/bold]   - 跳过当前版本，生成新的迭代假设")
    console.print("  [bold]continue[/bold] - 确认问题已解决，继续执行")
    console.print("  或输入任意说明文字（将记录到复盘卡）\n")

    response = Prompt.ask("请选择操作", default="continue")
    return response
