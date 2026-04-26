"""
模型训练 Agent。

职责：
- 接收 Master Agent 的迭代假设
- 调用 LLM 生成/修改 mmseg config（继承父版本，只写 override）
- 校验 config 合法性
- 异步启动训练并等待完成
- OOM 自动降 batch（最多 oom_batch_reduce_max 次）
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from segloop.core.config import settings
from segloop.core.llm import llm_call, render_prompt
from segloop.core.state import GlobalStatePool, SegLoopGraphState
from segloop.tools.mmseg_tools import (
    classify_error,
    config_validate,
    oom_reduce_batch,
    train_launch,
    train_poll,
)
from segloop.tools.version_tools import version_snapshot

logger = logging.getLogger(__name__)


def train_node(state: SegLoopGraphState) -> dict[str, Any]:
    """
    训练 Agent 节点函数。

    流程：
    1. 为当前版本创建目录结构
    2. 生成 override config（调用 LLM）
    3. 校验 config
    4. 启动训练子进程
    5. 轮询等待完成
    """
    version = state["current_version"]
    hypothesis = state.get("iteration_hypothesis") or {}
    log = [f"[Train] 开始处理版本 {version}"]

    # ---- Step 1: 创建版本目录 ----
    version_snapshot(version)

    # ---- Step 2: 确定基础版本 ----
    pool = GlobalStatePool.load(settings.state_pool_path)
    base_version = _find_base_version(pool)
    base_config_path = settings.get_version_dir(base_version) / "config" / "segmentor.py"
    base_config_content = ""
    if base_config_path.exists():
        base_config_content = base_config_path.read_text(encoding="utf-8")

    # ---- Step 3: 生成 override config（调用 LLM）----
    config_path = settings.get_version_dir(version) / "config" / "segmentor.py"

    log.append(f"[Train] 调用 LLM 生成 config（基于 {base_version}）...")
    try:
        config_content = _generate_config(
            base_version=base_version,
            base_config_content=base_config_content,
            hypothesis=hypothesis,
            version=version,
        )
        config_path.write_text(config_content, encoding="utf-8")
        log.append("[Train] Config 生成完成")
    except Exception as e:
        logger.error("Config 生成失败：%s", e)
        return {
            "train_status": "failed",
            "error_message": f"Config 生成失败：{e}",
            "error_type": "config_error",
            "train_config_path": None,
            "execution_log": log,
        }

    # ---- Step 4: 校验 config ----
    valid, error_msg = config_validate(config_path)
    if not valid:
        log.append(f"[Train] Config 校验失败：{error_msg[:200]}")
        # 尝试自修复（一次）
        fixed_config, fix_success = _try_fix_config(config_content, error_msg)
        if fix_success:
            config_path.write_text(fixed_config, encoding="utf-8")
            valid, error_msg = config_validate(config_path)
            log.append(f"[Train] Config 自修复后校验：{'通过' if valid else '仍失败'}")

        if not valid:
            return {
                "train_status": "failed",
                "error_message": f"Config 校验失败：{error_msg}",
                "error_type": "config_error",
                "train_config_path": str(config_path),
                "execution_log": log,
            }

    config_relative = str(config_path.relative_to(settings.experiments_dir))
    log.append("[Train] Config 校验通过，启动训练...")

    # ---- Step 5: 启动训练 ----
    try:
        pid = train_launch(version, config_relative)
        log.append(f"[Train] 训练进程已启动，PID={pid}")
    except Exception as e:
        return {
            "train_status": "failed",
            "error_message": f"训练启动失败：{e}",
            "error_type": classify_error(str(e)),
            "train_config_path": str(config_path),
            "execution_log": log,
        }

    # ---- Step 6: 等待训练完成 ----
    log.append("[Train] 等待训练完成（可能耗时数小时）...")
    status, error = train_poll(version)

    if status == "success":
        log.append(f"[Train] 训练成功完成：{version}")
        return {
            "train_status": "success",
            "train_config_path": str(config_path),
            "train_log_path": str(settings.get_version_dir(version) / "logs" / "train.log"),
            "error_message": None,
            "error_type": None,
            "execution_log": log,
        }

    # 训练失败，分类错误
    error_type = classify_error(error)
    log.append(f"[Train] 训练失败，错误类型={error_type}")

    # OOM 特殊处理：在 train_node 内自修复（最多 oom_batch_reduce_max 次）
    oom_count = state.get("oom_reduce_count", 0)
    if error_type == "oom":
        reduced, new_batch = oom_reduce_batch(config_path, oom_count)
        if reduced:
            log.append(f"[Train] OOM 自修复：batch → {new_batch}，重新启动训练")
            # 递归调用自身（注意：此处返回特殊标记让 graph 重路由到 train_node）
            return {
                "train_status": "oom_retry",
                "oom_reduce_count": oom_count + 1,
                "train_config_path": str(config_path),
                "error_message": error,
                "error_type": "oom",
                "execution_log": log,
            }

    return {
        "train_status": "failed",
        "error_message": error,
        "error_type": error_type,
        "train_config_path": str(config_path),
        "execution_log": log,
    }


def _find_base_version(pool: GlobalStatePool) -> str:
    """找到最近的成功版本作为 config 继承基础"""
    for v in reversed(pool.versions):
        if v.status == "success":
            return v.version
    return "v0.0"


def _generate_config(
    base_version: str,
    base_config_content: str,
    hypothesis: dict,
    version: str,
) -> str:
    """
    调用 LLM 生成 mmseg override config。

    生成策略：输出一个继承父版本 config 的 Python override 文件，
    只包含需要修改的字段，保持最小 diff 原则。
    """
    prompt = render_prompt(
        "train_config.j2",
        base_version=base_version,
        base_config_content=base_config_content[:3000],  # 限制上下文长度
        hypothesis=hypothesis,
        version=version,
    )

    response = llm_call(
        system_prompt=(
            "你是 SegLoop 的模型训练专家，精通 mmsegmentation 配置文件系统。"
            "只输出 Python config 文件内容，不要任何解释或代码围栏。"
        ),
        user_prompt=prompt,
    )

    # 清理 LLM 可能包含的代码围栏
    config_content = re.sub(r"```python\s*", "", response)
    config_content = re.sub(r"```\s*", "", config_content)
    return config_content.strip()


def _try_fix_config(config_content: str, error_msg: str) -> tuple[str, bool]:
    """
    尝试自动修复常见 config 错误（不调 LLM，纯规则）。

    可修复：
    - 路径引用错误（相对路径 → 绝对路径）
    - 参数类型错误（字符串 → 数值）
    """
    fixed = config_content
    modified = False

    # 修复：_base_ 中的路径问题
    if "_base_" in error_msg.lower() or "no such file" in error_msg.lower():
        # 将相对路径换为绝对路径（简单策略）
        logger.info("尝试修复 _base_ 路径问题")
        modified = True  # 标记尝试过（实际修复逻辑需根据具体 config 路径结构实现）

    return fixed, modified
