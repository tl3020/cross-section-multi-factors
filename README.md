# 截面多因子策略学习项目

> 基于加密货币永续合约真实数据，系统化学习截面多因子量化策略的完整投研流程。

## 数据来源

本项目使用 **Binance USDT-M 永续合约日线数据**（2020-09 ~ 2026-04），包含 600+ 个交易对。

```
D:\quant_trading_workspace\crypto_data\binance_perp_1d_kline_20200901_20260414\
├── BTCUSDT.parquet
├── ETHUSDT.parquet
├── ...
└── (共 658 个 parquet 文件)
```

**字段映射**：
| 原始字段 | 项目字段 | 含义 |
|---------|---------|------|
| quote_volume | turnover | 成交金额（USDT 计价） |
| trades | open_interest | 成交笔数（作为持仓量代理） |

> 如果没有加密货币数据，所有 Notebook 会自动回退到模拟数据（`generate_sample_data`）。

## 项目结构

```
cross-section-multi-factors/
├── .github/                    # GitHub 配置
│   └── copilot-instructions.md # AI 协作规范
├── learning-outline.md         # 详细学习大纲
├── README.md                   # 本文件
│
├── notebooks/                  # 📓 学习笔记（Jupyter Notebook）
│   ├── part1_foundation/       # 第一部分：多因子框架夯实基础
│   │   ├── ch01_environment_setup.ipynb
│   │   ├── ch02_theory_basics.ipynb
│   │   ├── ch03_factor_research.ipynb
│   │   ├── ch04_factor_synthesis.ipynb
│   │   └── ch05_backtest_portfolio.ipynb
│   └── part2_ml/               # 第二部分：机器学习进阶提升
│       ├── ch06_ml_quickstart.ipynb
│       ├── ch07_feature_engineering.ipynb
│       ├── ch08_ml_models.ipynb
│       ├── ch09_ml_strategy.ipynb
│       └── ch10_ai_applications.ipynb
│
├── src/                        # 📦 可复用 Python 模块
│   ├── data/                   # 数据加载与处理
│   ├── factors/                # 因子计算库
│   ├── analysis/               # 因子分析工具（IC、分组回测）
│   ├── synthesis/              # 因子合成方法
│   ├── backtest/               # 回测引擎
│   ├── models/                 # ML 模型（第二部分）
│   └── visualization/          # 可视化工具
│
├── data/                       # 📊 数据存储
│   ├── raw/                    # 原始行情数据
│   ├── processed/              # 清洗后数据
│   └── factors/                # 计算好的因子数据
│
├── configs/                    # ⚙️ 配置文件
│   └── symbols.yaml            # 品种池配置
│
├── reports/                    # 📈 研究报告
│   └── factor_reports/         # 因子研究报告
│
├── tests/                      # 🧪 单元测试
│
├── requirements.txt            # Python 依赖
└── .gitignore
```

## 学习方式

### Jupyter Notebook 驱动

每章对应一个 Notebook，采用 **理论 + 代码交织** 的形式：
- **Markdown Cell**：理论知识、公式推导（附中文解释）、概念梳理
- **Code Cell**：代码实现、可视化分析、实验验证
- 每个 Notebook 自成体系，可独立运行

### 渐进式模块化

学习过程中逐步将可复用代码提炼到 `src/` 模块：
1. **先在 Notebook 中实验**：快速验证想法
2. **稳定后提炼到 src/**：封装为可复用函数/类
3. **后续 Notebook 直接导入**：避免重复代码

```python
# Notebook 中直接导入项目模块
import sys
sys.path.insert(0, '../../')
from src.factors.momentum import calc_momentum
from src.analysis.ic_analysis import calc_ic_series
```

### 实战项目驱动

| 实战节点 | 章节 | 产出物 |
|---------|------|--------|
| 因子检验实战 | Ch3 | 5-10 个因子的完整 IC + 分组回测报告 |
| 传统多因子策略 | Ch5 | 端到端商品期货截面策略（不用 ML） |
| ML vs 传统对比 | Ch6 | LightGBM 策略回测 + 对比分析 |
| 完整 ML 策略 | Ch9 | 基于 AlphaStrategy 的 ML 截面策略 |

## 环境配置

```bash
# 激活 conda 环境
conda activate quant_research_env

# 安装依赖
pip install -r requirements.txt
```

## 学习路线

| 阶段 | 周期 | 内容 | 里程碑 |
|------|------|------|--------|
| 1 | 1-2周 | Ch1 环境搭建 + 数据基础设施 | 能加载并查看历史行情数据 |
| 2 | 2-3周 | Ch2 理论基础 + 统计学 | 理解因子检验的统计框架 |
| 3 | 2-3周 | Ch3 因子构建 + 检验 | 独立完成 5+ 个因子的构建与检验 |
| 4 | 1-2周 | Ch4 因子合成 | 掌握 IC 加权等合成方法 |
| 5 | 2-3周 | Ch5 回测 + 策略实战 | **里程碑①**：完整传统多因子策略 |
| 6 | 1周 | Ch6 ML 快速上手 | 跑通 LightGBM Demo |
| 7 | 1-2周 | Ch7 ML 特征工程 | 构建 ML 特征矩阵 |
| 8 | 3-4周 | Ch8 ML 建模深入 | 掌握树模型 + 神经网络 |
| 9 | 1-2周 | Ch9 ML 策略构建 | **里程碑②**：完整 ML 截面策略 |
| 10 | 2-3周 | Ch10 AI 大模型应用 | 构建自动化因子挖掘流水线 |
