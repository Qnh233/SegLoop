"""
mmsegmentation 工具集。

负责：
- config 合法性校验（config_validate）
- 训练进程异步启动与状态轮询（train_launch / train_poll）
- OOM 自动降 batch（oom_reduce_batch）
- 模块级源码改写（module_patch，MVP 阶段需人工审批后方可使用）
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

from segloop.core.config import settings

logger = logging.getLogger(__name__)


# ============================================================
# Config 校验
# ============================================================


def config_validate(config_path: Path) -> tuple[bool, str]:
    """
    调用 mmseg 的 Config.fromfile 验证 config 合法性。

    Returns:
        (is_valid, error_message)。is_valid=True 时 error_message 为空字符串。
    """
    if not config_path.exists():
        return False, f"config 文件不存在：{config_path}"

    # 构造一次性验证命令：python -c "from mmengine import Config; Config.fromfile('...')"
    validate_script = (
        f"from mmengine import Config; "
        f"c = Config.fromfile('{config_path.as_posix()}'); "
        f"print('OK')"
    )

    cmd = _wrap_with_backend(["python", "-c", validate_script])
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0 and "OK" in result.stdout:
            return True, ""
        error = result.stderr.strip() or result.stdout.strip()
        return False, error
    except subprocess.TimeoutExpired:
        return False, "config 验证超时（60s）"
    except Exception as e:
        return False, str(e)


# ============================================================
# 训练启动与轮询
# ============================================================


# 进程运行状态文件约定：
#   experiments/vX.Y/logs/train.pid   — 进程 PID
#   experiments/vX.Y/logs/train.status — "running" | "success" | "failed"


def train_launch(version: str, config_relative_path: str) -> int:
    """
    异步启动训练进程，将 PID 写入 {version}/logs/train.pid。

    Args:
        version:              版本号，如 v1.0
        config_relative_path: 相对于 experiments_dir 的 config 路径

    Returns:
        子进程 PID
    """
    logs_dir = settings.get_version_dir(version) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    cmd = settings.get_train_command(version, config_relative_path)
    log_file = logs_dir / "train.log"
    status_file = logs_dir / "train.status"
    pid_file = logs_dir / "train.pid"

    status_file.write_text("running", encoding="utf-8")

    # 将 stdout/stderr 重定向到 train.log
    with log_file.open("w", encoding="utf-8") as log_fp:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )

    pid_file.write_text(str(proc.pid), encoding="utf-8")
    logger.info("训练进程已启动：pid=%d，version=%s", proc.pid, version)

    # 注册退出回调，训练结束后更新 status 文件
    # 使用独立线程监控进程退出（不阻塞主进程）
    import threading

    def _monitor(p: subprocess.Popen, sf: Path) -> None:
        p.wait()
        sf.write_text(
            "success" if p.returncode == 0 else "failed",
            encoding="utf-8",
        )
        logger.info("训练进程结束：pid=%d，returncode=%d", p.pid, p.returncode)

    t = threading.Thread(target=_monitor, args=(proc, status_file), daemon=True)
    t.start()

    return proc.pid


def train_poll(version: str, timeout_hours: float = 24.0) -> tuple[str, str]:
    """
    轮询训练状态直到完成或超时。

    Args:
        version:       版本号
        timeout_hours: 最长等待时间（小时），超时视为失败

    Returns:
        (status, error_msg)。status 为 "success" 或 "failed"，
        error_msg 在 failed 时包含错误摘要。
    """
    status_file = settings.get_version_dir(version) / "logs" / "train.status"
    log_file = settings.get_version_dir(version) / "logs" / "train.log"
    deadline = time.time() + timeout_hours * 3600
    poll_interval = settings.train_poll_interval

    while time.time() < deadline:
        if status_file.exists():
            status = status_file.read_text(encoding="utf-8").strip()
            if status in ("success", "failed"):
                error_msg = ""
                if status == "failed":
                    error_msg = _extract_last_error(log_file)
                return status, error_msg
        logger.info("训练进行中（version=%s），%d 秒后再次检查...", version, poll_interval)
        time.sleep(poll_interval)

    # 超时
    _write_status(version, "failed")
    return "failed", f"训练超时（>{timeout_hours}h），请检查 GPU 资源"


def _write_status(version: str, status: str) -> None:
    status_file = settings.get_version_dir(version) / "logs" / "train.status"
    status_file.write_text(status, encoding="utf-8")


def _extract_last_error(log_file: Path, tail_lines: int = 30) -> str:
    """从日志文件末尾提取错误信息"""
    if not log_file.exists():
        return "日志文件不存在"
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(lines[-tail_lines:])
        return tail
    except Exception as e:
        return str(e)


# ============================================================
# OOM 自动降 batch
# ============================================================


def oom_reduce_batch(config_path: Path, reduce_count: int) -> tuple[bool, int]:
    """
    在 config 文件中将 batch_size 减半（最多降 oom_batch_reduce_max 次）。

    Args:
        config_path:  mmseg config 文件路径
        reduce_count: 已降次数

    Returns:
        (success, new_batch_size)。success=False 表示已达到降次上限。
    """
    if reduce_count >= settings.oom_batch_reduce_max:
        return False, -1

    content = config_path.read_text(encoding="utf-8")

    # 匹配 samples_per_gpu=N 或 batch_size=N 模式（mmseg 常见写法）
    patterns = [
        (r"(samples_per_gpu\s*=\s*)(\d+)", "samples_per_gpu"),
        (r"(batch_size\s*=\s*)(\d+)", "batch_size"),
    ]

    modified = False
    new_batch = -1
    for pattern, field in patterns:
        match = re.search(pattern, content)
        if match:
            old_val = int(match.group(2))
            new_val = max(1, old_val // 2)
            content = re.sub(pattern, rf"\g<1>{new_val}", content)
            new_batch = new_val
            modified = True
            logger.info("OOM 降 batch：%s %d → %d", field, old_val, new_val)
            break

    if modified:
        config_path.write_text(content, encoding="utf-8")

    return modified, new_batch


# ============================================================
# 错误类型分类
# ============================================================


def classify_error(error_text: str) -> str:
    """
    分析错误文本，返回错误类型标签。

    Returns:
        "oom" | "config_error" | "env_error" | "network_error" | "unknown"
    """
    text_lower = error_text.lower()

    if any(kw in text_lower for kw in ["out of memory", "cuda out", "oom", "memory error"]):
        return "oom"

    if any(kw in text_lower for kw in [
        "keyerror", "attributeerror", "config", "mmengine",
        "registryerror", "build_from_cfg", "type error"
    ]):
        return "config_error"

    if any(kw in text_lower for kw in [
        "cuda driver", "nccl", "cudnn", "importerror",
        "modulenotfounderror", "no module"
    ]):
        return "env_error"

    if any(kw in text_lower for kw in [
        "connection", "timeout", "url", "http", "ssl",
        "requests.exceptions"
    ]):
        return "network_error"

    return "unknown"


# ============================================================
# Module Patch（源码级改写，MVP 阶段需人工审批后方可使用）
# ============================================================


def module_patch(
    module_relative_path: str,
    patch_content: str,
    version: str,
) -> tuple[bool, str]:
    """
    对 mmseg 模块进行源码级改写，改写前自动备份原文件。

    ⚠️  MVP 阶段高风险操作，仅在 Research Agent 明确要求且人工审批后调用。

    Args:
        module_relative_path: 相对于 mmseg_base_dir 的模块路径，如 mmseg/models/decode_heads/fcn_head.py
        patch_content:        改写后的完整文件内容（非 diff patch）
        version:              当前版本号（备份文件存入 src_patches/ 目录）

    Returns:
        (success, message)
    """
    module_abs = settings.mmseg_base_dir / module_relative_path
    if not module_abs.exists():
        return False, f"模块文件不存在：{module_abs}"

    # 备份原文件
    backup_dir = settings.get_version_dir(version) / "src_patches"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_name = module_relative_path.replace("/", "_").replace("\\", "_")
    backup_path = backup_dir / f"{backup_name}.original"
    backup_path.write_text(module_abs.read_text(encoding="utf-8"), encoding="utf-8")

    # 写入新内容
    module_abs.write_text(patch_content, encoding="utf-8")

    # 记录 diff（备份 vs 新版）
    diff_result = subprocess.run(
        ["diff", "-u", str(backup_path), str(module_abs)],
        capture_output=True, text=True,
    )
    diff_path = backup_dir / f"{backup_name}.diff"
    diff_path.write_text(diff_result.stdout, encoding="utf-8")

    logger.info("module_patch 成功：%s，版本=%s", module_relative_path, version)
    return True, f"备份已存至 {backup_path}，diff 已记录至 {diff_path}"


def module_rollback(module_relative_path: str, version: str) -> tuple[bool, str]:
    """回滚 module_patch，恢复备份文件"""
    backup_dir = settings.get_version_dir(version) / "src_patches"
    backup_name = module_relative_path.replace("/", "_").replace("\\", "_")
    backup_path = backup_dir / f"{backup_name}.original"

    if not backup_path.exists():
        return False, f"备份文件不存在：{backup_path}"

    module_abs = settings.mmseg_base_dir / module_relative_path
    module_abs.write_text(backup_path.read_text(encoding="utf-8"), encoding="utf-8")
    logger.info("module_rollback 成功：%s", module_relative_path)
    return True, "已恢复原始文件"


# ============================================================
# 环境一致性校验
# ============================================================


def env_health_check() -> tuple[bool, str]:
    """
    验证 mmseg 环境可用性。

    Returns:
        (healthy, message)
    """
    check_script = (
        "import torch, mmseg, mmengine; "
        "print(f'torch={torch.__version__}, mmseg={mmseg.__version__}, "
        "cuda={torch.cuda.is_available()}')"
    )
    cmd = _wrap_with_backend(["python", "-c", check_script])
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            return True, result.stdout.strip()
        return False, result.stderr.strip()
    except Exception as e:
        return False, str(e)


def _wrap_with_backend(base_cmd: list[str]) -> list[str]:
    """根据 train_backend 包装基础命令"""
    if settings.train_backend == "conda":
        return ["conda", "run", "-n", settings.conda_env_name] + base_cmd
    if settings.train_backend == "docker":
        # 交互式短命令，使用 docker run
        return [
            "docker", "run", "--gpus", "all", "--rm",
            settings.docker_image,
        ] + base_cmd
    return base_cmd
