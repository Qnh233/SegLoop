# v0.0 基线实验报告

> 版本：v0.0 | 状态：基线（人工跑通）

## 说明

此版本为 SegLoop-MVP 的人工基线，需在启动自动化闭环前由研究者手动完成：

1. 配置 mmseg 环境（Docker 或 Conda）
2. 使用 UperNet-R50 + ADE20K 跑通官方训练流程
3. 执行 `python scripts/run_once.py init-baseline --baseline-miou <实际mIoU>` 导入结果

## 基线信息

| 字段 | 值 |
|------|-----|
| 模型 | UperNet-R50 |
| 数据集 | ADE20K |
| mIoU | （待填入） |
| 训练 Epoch | 160 |
| Batch Size | 16 |
| 学习率 | 0.01 |

## 参考配置

使用 mmseg 官方配置：
`configs/upernet/upernet_r50_4xb4-160k_ade20k-512x512.py`

---
*此文件为占位文档，导入基线后将自动更新*
