"""
全局状态池（GlobalStatePool）与 LangGraph 图状态（SegLoopGraphState）定义。

GlobalStatePool：持久化到磁盘的长期实验状态，是整个系统的数据契约。
SegLoopGraphState：LangGraph 执行期间的内存状态，每个节点读写此状态。
"""

from __future__ import annotations

import operator
from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional

from pydantic import BaseModel, Field


# ============================================================
# 持久化状态：GlobalStatePool
# ============================================================


class VersionRecord(BaseModel):
    """单个实验版本的元数据"""

    version: str
    miou: float = 0.0
    # "success" | "failed" | "in_progress" | "skipped"
    status: str = "in_progress"
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    hypothesis: str = ""
    notes: str = ""
    # 各类别 IoU 快照（用于消融汇总表）
    per_class_iou: dict[str, float] = Field(default_factory=dict)


class HumanReviewRequest(BaseModel):
    """人工介入请求记录"""

    request_id: str
    # "debug_max_retry" | "sota_high_difficulty" | "manual"
    reason: str
    context: dict = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    resolved: bool = False
    response: Optional[str] = None


class GlobalStatePool(BaseModel):
    """
    全局状态池 — 整个系统的数据契约，持久化到 state_pool.json。

    注意：字段名一旦定义不要轻易修改，其他模块依赖此 schema。
    """

    # ---- 迭代状态 ----
    current_round: int = 0
    best_version: str = "v0.0"
    best_miou: float = 0.0
    baseline_miou: float = 0.0

    # ---- 版本列表 ----
    versions: list[VersionRecord] = Field(default_factory=list)

    # ---- 人工介入队列 ----
    pending_human_review: list[HumanReviewRequest] = Field(default_factory=list)

    # ---- 任务配置（初始化后不变）----
    dataset: str = "ADE20K"
    task: str = "semantic_segmentation"
    target_metric: dict = Field(default_factory=lambda: {"mIoU": 0.0})
    max_rounds: int = 10

    # ---- 系统相位 ----
    # "init" | "iterating" | "done" | "paused_for_human"
    phase: str = "init"

    # ============================================================
    # 持久化方法
    # ============================================================

    def save(self, path: Path) -> None:
        """持久化到 JSON 文件"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "GlobalStatePool":
        """从 JSON 文件加载，文件不存在时返回空状态"""
        if not path.exists():
            return cls()
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    # ============================================================
    # 版本管理方法
    # ============================================================

    def get_version(self, version_id: str) -> Optional[VersionRecord]:
        """按版本号查询版本记录"""
        for v in self.versions:
            if v.version == version_id:
                return v
        return None

    def add_version(self, record: VersionRecord) -> None:
        """
        新增或更新版本记录。

        若版本号已存在则覆盖（用于 in_progress → success/failed 的状态转换）。
        同时更新全局最优版本。
        """
        self.versions = [v for v in self.versions if v.version != record.version]
        self.versions.append(record)
        if record.status == "success" and record.miou > self.best_miou:
            self.best_miou = record.miou
            self.best_version = record.version

    def next_main_version_id(self) -> str:
        """生成下一个主线版本号，如 v3.0"""
        return f"v{self.current_round + 1}.0"

    def next_ablation_version_id(self, ablation_branch: int) -> str:
        """生成消融分支版本号，如 v3.2"""
        return f"v{self.current_round}.{ablation_branch}"

    def add_human_review_request(self, request: HumanReviewRequest) -> None:
        """添加人工介入请求并将系统状态切换为 paused_for_human"""
        self.pending_human_review.append(request)
        self.phase = "paused_for_human"

    def resolve_review_request(self, request_id: str, response: str) -> bool:
        """标记人工介入请求为已解决"""
        for req in self.pending_human_review:
            if req.request_id == request_id:
                req.resolved = True
                req.response = response
                return True
        return False

    @property
    def target_miou(self) -> float:
        """从 target_metric 中提取 mIoU 目标值"""
        return float(self.target_metric.get("mIoU", 0.0))

    @property
    def version_ids(self) -> list[str]:
        """所有版本号列表"""
        return [v.version for v in self.versions]


# ============================================================
# LangGraph 图状态：SegLoopGraphState
# ============================================================

from typing import TypedDict  # noqa: E402（保持与 Pydantic 导入分离）


class SegLoopGraphState(TypedDict):
    """
    LangGraph 图执行期间的状态。

    每个节点接收完整状态，返回需要更新的字段（dict）。
    带有 Annotated[list, operator.add] 的字段会追加而非覆盖。
    """

    # ---- 来自 GlobalStatePool 的关键字段（每轮开始时同步）----
    current_round: int
    dataset: str
    target_miou: float
    max_rounds: int
    baseline_miou: float
    best_version: str
    best_miou: float

    # ---- 当前轮次状态 ----
    current_version: str
    # 迭代假设：{description, config_changes, source, risk_level, expected_improvement}
    iteration_hypothesis: Optional[dict]

    # ---- 训练状态 ----
    # "pending" | "running" | "success" | "failed"
    train_status: str
    train_pid: Optional[int]
    train_log_path: Optional[str]
    train_config_path: Optional[str]
    # OOM 降 batch 次数计数
    oom_reduce_count: int

    # ---- 评估结果 ----
    # {miou, per_class_iou, loss_curve, weak_classes, improved_classes, degraded_classes}
    metrics: Optional[dict]

    # ---- Debug 状态 ----
    error_message: Optional[str]
    # "config_error" | "oom" | "env_error" | "network_error" | "unknown"
    error_type: Optional[str]
    retry_count: int
    # 追加模式：每次 debug 尝试都追加记录
    debug_history: Annotated[list[dict], operator.add]

    # ---- 人工介入 ----
    human_review_requested: bool
    human_review_reason: Optional[str]
    human_review_context: Optional[dict]
    human_review_response: Optional[str]

    # ---- Research Agent 输出 ----
    # [{title, description, adaptability_score, difficulty_score, source_url, open_source}]
    sota_proposals: Optional[list[dict]]

    # ---- 经验库预警与提示 ----
    failure_warnings: Optional[list[str]]
    success_hints: Optional[list[str]]

    # ---- 执行日志（不传给 LLM，用于调试）----
    execution_log: Annotated[list[str], operator.add]
