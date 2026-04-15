# 使用指南

> 截面多因子策略学习项目 — 从零到实战的完整使用手册

---

## 1. 环境准备

### 1.1 激活 Conda 环境

```bash
conda activate quant_research_env
```

### 1.2 安装依赖

```bash
cd d:\quant_trading_workspace\learning\cross-section-multi-factors
pip install -r requirements.txt
```

核心依赖：
| 库 | 用途 |
|---|------|
| numpy / pandas | 数据计算 |
| scipy | 统计检验、优化 |
| matplotlib | 可视化 |
| pyyaml | 配置文件加载 |

> Part 2 (ML 进阶) 的依赖在 `requirements.txt` 中已注释，需要时取消注释再安装。

### 1.3 验证安装

打开 `notebooks/part1_foundation/ch01_environment_setup.ipynb`，逐 Cell 运行。如果全部通过，环境就绑完毕。

---

## 2. 项目结构

```
cross-section-multi-factors/
├── configs/
│   └── symbols.yaml            # 品种池配置（25个商品期货）
├── data/                        # 数据存放目录（gitignore）
├── notebooks/
│   ├── part1_foundation/        # 第一阶段：多因子框架基础
│   │   ├── ch01_environment_setup.ipynb
│   │   ├── ch02_theory_basics.ipynb
│   │   ├── ch03_factor_research.ipynb
│   │   ├── ch04_factor_synthesis.ipynb
│   │   └── ch05_backtest_portfolio.ipynb
│   └── part2_ml/                # 第二阶段：ML 赋能
│       ├── ch06_ml_quickstart.ipynb
│       ├── ch07_feature_engineering.ipynb
│       ├── ch08_ml_models.ipynb
│       ├── ch09_ml_strategy.ipynb
│       └── ch10_ai_applications.ipynb
├── src/                         # 可复用代码模块
│   ├── data/                    # 数据层
│   │   ├── loader.py            # 数据加载 & 样本数据生成
│   │   └── cleaner.py           # 因子预处理流水线
│   ├── factors/                 # 因子层（5个因子族）
│   │   ├── momentum.py          # 动量因子
│   │   ├── volatility.py        # 波动率因子
│   │   ├── liquidity.py         # 流动性因子
│   │   ├── futures_specific.py  # 期货特有因子
│   │   └── technical.py         # 技术指标因子
│   ├── analysis/                # 分析层
│   │   ├── ic_analysis.py       # IC / ICIR / IC衰减
│   │   └── group_backtest.py    # 分组回测 & 一站式检验
│   ├── synthesis/               # 合成层
│   │   └── methods.py           # 5种因子合成方法
│   ├── backtest/                # 回测层
│   │   ├── engine.py            # 截面回测引擎
│   │   ├── cost_model.py        # 交易成本模型
│   │   └── metrics.py           # 绩效指标计算
│   ├── visualization/           # 可视化层
│   │   └── plots.py             # 图表工具集
│   └── models/                  # ML模型层
│       ├── base.py              # AlphaModel 抽象基类
│       ├── linear.py            # Ridge / Lasso / ElasticNet
│       ├── tree.py              # LightGBM / XGBoost
│       ├── nn.py                # MLP / LSTM（PyTorch）
│       ├── trainer.py           # Walk-Forward / Purged K-Fold
│       └── features.py          # 特征矩阵构建 & 预处理
├── reports/                     # 分析报告输出
├── tests/                       # 单元测试
├── learning-outline.md          # 完整学习大纲（10章）
├── requirements.txt             # 依赖清单
└── README.md                    # 项目说明
```

---

## 3. 学习路线

### 第一阶段：多因子框架基础（Ch1-Ch5）

按以下顺序学习，每章对应一个 Notebook：

| 顺序 | Notebook | 核心内容 | 预计时长 |
|------|----------|---------|---------|
| 1 | `ch01_environment_setup` | 环境验证、Panel Data 概念、数据探索 | 1-2h |
| 2 | `ch02_theory_basics` | CAPM、Grinold 定律、统计检验、Fama-MacBeth 回归 | 2-3h |
| 3 | `ch03_factor_research` | **重点** — 5族因子构建、预处理、IC/分组回测、因子筛选 | 4-6h |
| 4 | `ch04_factor_synthesis` | 5种合成方法实证对比 | 2-3h |
| 5 | `ch05_backtest_portfolio` | 端到端策略、参数敏感性、稳健性检验 | 3-4h |

**建议方式**：
1. 先通读 Markdown Cell 理解概念和公式
2. 逐 Cell 运行代码，观察输出
3. **动手实验**：修改参数（调仓频率、因子周期、分组数等），观察结果变化
4. 尝试自己新增因子，走通 `full_factor_test()` 检验流程

### 第二阶段：ML 赋能（Ch6-Ch10）

在完成第一阶段后，进入 ML 进阶：

| 顺序 | Notebook | 核心内容 | 预计时长 |
|------|----------|---------|----------|
| 6 | `ch06_ml_quickstart` | LightGBM 入门、Walk-Forward 验证、ML vs 传统对比 | 2-3h |
| 7 | `ch07_feature_engineering` | 特征矩阵构建、标签设计、特征选择 | 3-4h |
| 8 | `ch08_ml_models` | 6 种模型对比、SHAP 解释、Optuna 调参 | 4-5h |
| 9 | `ch09_ml_strategy` | ML 驱动策略回测、过拟合检测、模型融合 | 3-4h |
| 10 | `ch10_ai_applications` | 研报解析、LLM 因子提取、Agent 因子挖掘 | 2-3h |

**ML 依赖安装**：进入 Part 2 前，取消 `requirements.txt` 中 ML 相关依赖的注释并安装：
```bash
pip install -r requirements.txt
```

---

## 4. 数据说明

### 4.1 真实数据（推荐）

本项目优先使用 **Binance USDT-M 永续合约日线数据**：

```
D:\quant_trading_workspace\crypto_data\binance_perp_1d_kline_20200901_20260414\
├── BTCUSDT.parquet    # 每个交易对一个 parquet 文件
├── ETHUSDT.parquet
├── ...（共 658 个文件）
```

- 时间范围：2020-09 ~ 2026-04
- 默认筛选：历史天数 ≥ 1000 天的品种（约 175 个）
- 字段映射：`quote_volume → turnover`，`trades → open_interest`

```python
from src.data.loader import load_crypto_data

data = load_crypto_data(min_history_days=1000)  # 175 个品种
```

### 4.2 模拟数据（回退方案）

如果没有真实数据，所有 Notebook 会自动回退到模拟数据：

- 20 个模拟品种，约 7 年日频数据
- 包含 OHLCV + turnover + open_interest
- 内置 GARCH 波动聚集、品种间相关性等真实特征

```python
from src.data.loader import generate_sample_data
data = generate_sample_data(seed=42)
```

> 每个 Notebook 都使用 `try/except` 自动切换：有真实数据就用真实数据，否则回退模拟数据。

---

## 5. 核心模块 API 速查

### 5.1 数据加载

```python
from src.data.loader import load_crypto_data, generate_sample_data

# 推荐：加载真实加密货币数据
data = load_crypto_data(min_history_days=1000)

# 回退：模拟数据
data = generate_sample_data(seed=42)

# 提取列
close = data[['close']]
turnover = data[['turnover']]  # 成交金额（Amihud 因子需要）
oi = data[['open_interest']]
```

### 5.2 因子计算

```python
from src.factors.momentum import momentum, path_momentum
from src.factors.volatility import realized_volatility
from src.factors.liquidity import amihud_illiquidity
from src.factors.technical import rsi, macd_histogram

mom_20 = momentum(close, period=20)           # 20日动量
rv = realized_volatility(close, period=20)    # 已实现波动率
illiq = amihud_illiquidity(close, turnover, 20) # Amihud非流动性（需要成交金额）
rsi_14 = rsi(close, period=14)                # RSI
```

### 5.3 因子预处理

```python
from src.data.cleaner import preprocess_factor

factor_clean = preprocess_factor(
    mom_20,
    fill_method='ffill',          # 缺失值前向填充
    winsorize_method='mad',       # MAD缩尾
    winsorize_n=3.0,
    standardize_method='zscore',  # Z-Score 标准化
)
```

### 5.4 IC 分析

```python
from src.analysis.ic_analysis import calc_ic, calc_ic_stats, calc_forward_return

fwd_ret = calc_forward_return(close, period=5)  # 5日前瞻收益
ic = calc_ic(factor_clean, fwd_ret, method='rank')
stats = calc_ic_stats(ic)
# stats: IC_mean, IC_std, ICIR, IC_t_stat, IC_positive_ratio, IC_skew, IC_kurtosis
```

### 5.5 一站式因子检验

```python
from src.analysis.group_backtest import full_factor_test

result = full_factor_test(factor_clean, fwd_ret, n_groups=5, ic_method='rank')
# result keys: ic_series, ic_stats, group_ret, group_cum_ret,
#              ls_return, group_stats, turnover
```

### 5.6 因子合成

```python
from src.synthesis.methods import equal_weight, ic_weighted, rolling_ic_weighted

# 等权合成
score = equal_weight(factor_df)

# IC 加权合成
score = ic_weighted(factor_df, ic_means_series)

# 滚动 IC 加权
score = rolling_ic_weighted(factor_df, fwd_ret, window=60)
```

### 5.7 回测

```python
from src.backtest.engine import CrossSectionBacktest
from src.backtest.cost_model import CostModel

bt = CrossSectionBacktest(
    cost_model=CostModel(commission_rate=0.0002, slippage_rate=0.0003),
    rebalance_freq='weekly',  # daily / weekly / monthly
    top_n=5,
    weight_method='equal',    # equal / signal / inv_vol
    long_only=False,
)
result = bt.run(signal=signal_df, close=close)
# result keys: daily_return, nav, turnover, positions, metrics
```

### 5.8 ML 特征与标签

```python
from src.models.features import build_feature_matrix, build_label, preprocess_features_for_ml

# 构建特征矩阵（~20个特征）
features = build_feature_matrix(close, high, low, open_, volume, oi, turnover=turnover)

# 构建标签
label = build_label(close, period=5, label_type='return')  # return / rank / class

# 对齐并清洗
X, y = preprocess_features_for_ml(features, label)
```

### 5.9 ML 模型训练

```python
from src.models.tree import LightGBMModel
from src.models.linear import RidgeModel
from src.models.trainer import walk_forward_split, walk_forward_train_predict

# Walk-Forward 分折
dates = X.index.get_level_values('date').unique().sort_values()
folds = walk_forward_split(dates, train_window=500, val_window=60, test_window=60, step=60)

# 训练并预测
pred = walk_forward_train_predict(lambda: LightGBMModel(n_estimators=100), X, y, folds)
```

### 5.10 可视化

```python
from src.visualization.plots import (
    plot_ic_series, plot_group_returns,
    plot_nav, plot_correlation_heatmap,
)

plot_ic_series(ic_series, title='IC 时序图')
plot_group_returns(group_cum_ret, title='分组累计收益')
plot_nav(nav_series, title='策略净值')
```

---

## 6. 常见问题

### Q1: Notebook 中 import 报错 `ModuleNotFoundError`
确保在 Notebook 第一个 Cell 执行了项目根目录设置：
```python
import sys; sys.path.insert(0, str(project_root))
```
每个 Notebook 开头已内置此代码。

### Q2: 中文字体显示为方块
Notebook 中已配置 SimHei / Microsoft YaHei。如果仍有问题，检查系统是否安装了这些字体，或替换为你系统中可用的中文字体。

### Q3: 如何添加自定义因子
1. 在 `src/factors/` 下新建模块或在已有模块中添加函数
2. 函数签名保持一致：输入为 MultiIndex DataFrame，输出为 MultiIndex DataFrame
3. 在 Notebook 中导入并使用 `full_factor_test()` 检验

### Q4: Part 2 ML 依赖安装报错
取消 `requirements.txt` 中 ML 部分的注释，确保已安装：
- `scikit-learn`, `lightgbm`, `xgboost` — 基础 ML
- `torch` — 神经网络（MLP/LSTM），需根据系统选择 CPU/GPU 版本
- `shap`, `optuna` — 模型解释与调参

如果 PyTorch 安装困难，Ch6-Ch9 中 MLP/LSTM 部分可跳过，其余模型不受影响。

### Q5: 如何更换数据源
1. 在 `src/data/loader.py` 中新增加载函数
2. 保持输出格式为 MultiIndex (date, symbol) 的 DataFrame
3. 必须包含列：`open, high, low, close, volume, turnover, open_interest`
4. 修改 Notebook 中的 `load_crypto_data()` 调用为你的加载函数

---

## 7. 学习大纲参考

完整的 10 章学习大纲详见 [learning-outline.md](learning-outline.md)，涵盖：
- **Part 1** (Ch1-5): 多因子框架系统化学习
- **Part 2** (Ch6-10): 机器学习赋能截面多因子策略
