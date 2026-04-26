"""
ChromaDB 双轨经验库封装。

两个独立的 collection：
- failure_memory：失败经验（防错导向，高精度匹配检索）
- success_memory：成功经验（直觉导向，模糊泛化检索）

所有写入都需要对应的"人工确认"标志，AI 自动生成的候选条目不直接入库。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from segloop.core.config import settings

logger = logging.getLogger(__name__)


def _get_chroma_client():
    """懒加载 ChromaDB 客户端"""
    try:
        import chromadb
    except Exception as e:
        raise ImportError(
            f"ChromaDB 不可用（{e}）。请确认 onnxruntime 已正确安装：pip install onnxruntime"
        ) from e

    db_path = settings.experience_db_path
    db_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(db_path))


def _get_embedding_fn():
    """获取文本嵌入函数（使用 sentence-transformers）"""
    from chromadb.utils import embedding_functions

    # 使用多语言模型，对中文研究笔记友好
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3",
    )


class FailureMemoryDB:
    """
    失败经验库。

    目标：让系统不犯同样的错。
    检索策略：高精度匹配（场景特征相似的历史坑）。
    """

    COLLECTION_NAME = "failure_memory"

    def __init__(self):
        self._client = None
        self._collection = None

    def _ensure_collection(self):
        """确保 collection 已初始化"""
        if self._collection is None:
            client = _get_chroma_client()
            embedding_fn = _get_embedding_fn()
            self._collection = client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=embedding_fn,
                metadata={"description": "失败经验库，防错导向"},
            )

    def add_failure(
        self,
        version: str,
        error_type: str,
        root_cause: str,
        fix_method: str,
        generalizable_rule: str = "",
        applicable_condition: str = "",
        trigger_config: str = "",
        confirmed_by_human: bool = True,
    ) -> str:
        """
        向失败经验库写入一条记录。

        Args:
            version:              出问题的版本号
            error_type:           错误类型
            root_cause:           根本原因（必须由人工填写）
            fix_method:           正确修复方式（必须由人工填写）
            generalizable_rule:   可泛化规则（选填）
            applicable_condition: 适用条件（选填）
            trigger_config:       触发问题的 config 特征
            confirmed_by_human:   必须为 True 才能写入

        Returns:
            条目 ID
        """
        if not confirmed_by_human:
            raise ValueError("失败经验必须经过人工确认才能写入")

        self._ensure_collection()

        entry_id = f"failure_{version}_{error_type}".replace(".", "_")
        document = (
            f"错误类型：{error_type}\n"
            f"根本原因：{root_cause}\n"
            f"修复方式：{fix_method}\n"
            f"可泛化规则：{generalizable_rule}\n"
            f"触发配置：{trigger_config}"
        )
        metadata = {
            "version": version,
            "error_type": error_type,
            "root_cause": root_cause[:200],
            "fix_method": fix_method[:200],
            "generalizable_rule": generalizable_rule[:200],
            "applicable_condition": applicable_condition[:100],
            "confirmed_by_human": confirmed_by_human,
        }

        self._collection.upsert(
            ids=[entry_id],
            documents=[document],
            metadatas=[metadata],
        )
        logger.info("失败经验已写入：%s", entry_id)
        return entry_id

    def query_similar(
        self,
        scene_description: str,
        n_results: int = 3,
    ) -> list[dict]:
        """
        检索与当前场景相似的失败经验。

        Args:
            scene_description: 当前场景描述（包含数据集特征、模型配置等）
            n_results:         返回条数

        Returns:
            失败经验列表，每项包含 {content, metadata, distance}
        """
        self._ensure_collection()

        try:
            count = self._collection.count()
            if count == 0:
                return []

            results = self._collection.query(
                query_texts=[scene_description],
                n_results=min(n_results, count),
            )

            output = []
            for i, doc in enumerate(results["documents"][0]):
                output.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })
            return output

        except Exception as e:
            logger.warning("失败经验库检索异常：%s", e)
            return []

    def count(self) -> int:
        """返回失败经验库中的记录数"""
        self._ensure_collection()
        return self._collection.count()


class SuccessMemoryDB:
    """
    成功经验库。

    目标：让系统越来越像你，培养个人科研直觉。
    检索策略：模糊泛化（相似条件下历史上什么方向有效）。
    """

    COLLECTION_NAME = "success_memory"

    def __init__(self):
        self._client = None
        self._collection = None

    def _ensure_collection(self):
        if self._collection is None:
            client = _get_chroma_client()
            embedding_fn = _get_embedding_fn()
            self._collection = client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=embedding_fn,
                metadata={"description": "成功经验库，直觉导向"},
            )

    def add_success(
        self,
        version: str,
        condition: dict,
        finding: str,
        delta_miou: float,
        note: str = "",
        confirmed_by_human: bool = True,
    ) -> str:
        """
        向成功经验库写入一条记录。

        Args:
            version:           成功版本号
            condition:         实验条件 {dataset, scale, baseline, ...}
            finding:           发现描述（如："focal loss + cosine schedule 优于 ce + step"）
            delta_miou:        相比基线的 mIoU 增量
            note:              补充说明（适用范围、注意事项）
            confirmed_by_human: 必须为 True 才能写入

        Returns:
            条目 ID
        """
        if not confirmed_by_human:
            raise ValueError("成功经验必须经过人工确认才能写入")

        self._ensure_collection()

        entry_id = f"success_{version}_{int(delta_miou * 100)}".replace(".", "_")
        condition_str = json.dumps(condition, ensure_ascii=False)
        document = (
            f"实验条件：{condition_str}\n"
            f"发现：{finding}\n"
            f"mIoU 增量：+{delta_miou:.2f}\n"
            f"备注：{note}"
        )
        metadata = {
            "version": version,
            "finding": finding[:300],
            "delta_miou": delta_miou,
            "dataset": condition.get("dataset", ""),
            "baseline": condition.get("baseline", ""),
            "note": note[:200],
            "confirmed_by_human": confirmed_by_human,
        }

        self._collection.upsert(
            ids=[entry_id],
            documents=[document],
            metadatas=[metadata],
        )
        logger.info("成功经验已写入：%s（delta_mIoU=+%.2f）", entry_id, delta_miou)
        return entry_id

    def query_similar(
        self,
        scene_description: str,
        n_results: int = 3,
    ) -> list[dict]:
        """检索与当前场景相似的成功经验"""
        self._ensure_collection()

        try:
            count = self._collection.count()
            if count == 0:
                return []

            results = self._collection.query(
                query_texts=[scene_description],
                n_results=min(n_results, count),
            )

            output = []
            for i, doc in enumerate(results["documents"][0]):
                output.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })
            return output

        except Exception as e:
            logger.warning("成功经验库检索异常：%s", e)
            return []

    def count(self) -> int:
        self._ensure_collection()
        return self._collection.count()


# 全局单例
failure_db = FailureMemoryDB()
success_db = SuccessMemoryDB()
