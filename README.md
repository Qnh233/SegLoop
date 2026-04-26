# SegLoop-MVP

> 面向语义分割的多智能体科研闭环系统

## 概述
SegLoop 是一个以语义分割任务为切入点的多智能体科研闭环系统，目前处于MVP阶段（**请广大开发者和深度学习研究者提出宝贵意见**【群体智能】），仅尝试适配 mmsegmentation 框架，目标是：

* 替代 90% 的重复性实验操作（配置调整、训练监控、指标记录）
* 让研究者的精力聚焦在假设提出与方向判断上
* 通过持续积累失败经验与成功经验，让系统随使用时间越来越"懂你"

### 设计原则
| 原则 | 含义|
|---|---|
|框架约束优先|基于 mmseg 操作，既可修改 config 也可修改模块源码，但所有修改必须通过版本管理留痕|
|角色专一性|每个 Agent 只做自己领域的事，跨域问题向上传递|
|人工介入明确化|系统清楚知道自己的边界，主动触发人工，不盲目消耗 token|
|经验持续积累|每轮迭代的成功与失败都结构化存储，系统随时间增长智慧|
|Token 成本可控|上下文隔离 + 结构化状态传递 + 重试次数硬限制|
### MVP 边界
* 任务类型：语义分割（后续可扩展）
* 工程框架：mmsegmentation（人工预配环境）
* 数据集范围：支持标准格式数据集（ADE20K / Cityscapes / 自定义 VOC 格式）
* 迭代轮次：单次任务最多 N 轮（可配置，默认 10 轮）
* 修改范围：config 文件 + mmseg 模块级源码（backbone/head/loss/neck），禁止修改 mmseg 核心调度逻辑

### 架构
```
┌─────────────────────────────────────────────────────┐
│                   人机交互层                          │
│  任务下发 / 人工审批 / 复盘卡填写 / 方向注入          │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│                   全局管控层                          │
│  Master Agent：任务拆解 / 流程调度 / 状态池管理        │
└──┬───────┬───────┬──────┬──────────┬────────────────┘
   │       │       │      │          │
┌──▼──┐ ┌──▼──┐ ┌──▼──┐ ┌─▼────┐ ┌──▼──────────┐
│数据  │ │模型  │ │评估  │ │研究  │ │  Debug      │
│处理  │ │训练  │ │分析  │ │检索  │ │  Agent      │
│Agent│ │Agent│ │Agent│ │Agent│ │（全局兜底）  │
└──┬──┘ └──┬──┘ └──┬──┘ └─┬────┘ └─────────────┘
   │       │       │      │
┌──▼───────▼───────▼──────▼──────────────────────────┐
│                   工程支撑层                          │
│  版本管理 / 双轨经验库 / 指标存储 / 可视化渲染         │
└─────────────────────────────────────────────────────┘
```
## 快速上手

### 1. 安装依赖

```bash
pip install -e ".[dev]"
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填写 ANTHROPIC_API_KEY 及 mmseg 路径
```

### 3. 预配 mmseg 环境（一次性人工操作）

```bash
# 方式A：Docker
docker build -t mmseg:latest docker/
docker run --gpus all mmseg:latest python -c "import mmseg; print(mmseg.__version__)"

# 方式B：Conda
conda env create -f docker/environment.yml
conda activate mmseg
```

### 4. 跑通基线（v0.0）

```bash
# 手动跑通 UperNet-R50 + ADE20K 基线，结果存入 experiments/v0.0/
python scripts/run_once.py --init-baseline
```

### 5. 启动自动化闭环

```bash
# 运行最多 10 轮自动迭代
segloop run --dataset ADE20K --target-miou 46.0 --max-rounds 10
```

### 6. 人工复盘

```bash
# 失败后填写复盘卡
segloop review --version v2.1

# 确认成功候选规律
segloop review --success v3.0
```

## 项目结构

```
SegLoop/
├── segloop/
│   ├── core/          # 状态池、LangGraph 图、LLM 封装、配置
│   ├── agents/        # 6 个专业 Agent
│   ├── tools/         # 工具函数（mmseg、指标、版本、检索、经验）
│   ├── memory/        # ChromaDB 经验库封装
│   ├── prompts/       # Jinja2 提示词模板
│   └── ui/            # 复盘卡 CLI 界面
├── experiments/       # 运行时生成的实验版本目录
├── scripts/           # 手动触发脚本
├── docker/            # Docker 环境文件
└── tests/             # 单元测试
```

## 开发里程碑

- **Week 1**：工程基座（状态池、版本管理、mmseg 工具、手动流水线）
- **Week 2**：核心 Agent（LangGraph 编排、3 轮自动迭代）
- **Week 3**：Research Agent + 双轨经验库
- **Week 4**：端到端联调 + 压力测试
