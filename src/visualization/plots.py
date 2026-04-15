"""可视化工具

因子分析与回测报告的图表生成。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False


def plot_ic_series(
    ic_series: pd.Series,
    title: str = "IC 时序图",
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """绘制 IC 时序图

    Parameters
    ----------
    ic_series : pd.Series
        逐期 IC 值
    title : str
        图表标题
    figsize : tuple
        图表大小

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # IC 时序柱状图
    ax = axes[0]
    colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in ic_series.values]
    ax.bar(ic_series.index, ic_series.values, color=colors, alpha=0.7, width=2)
    ax.axhline(y=ic_series.mean(), color="blue", linestyle="--", label=f"均值={ic_series.mean():.4f}")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_title(f"{title}")
    ax.set_ylabel("IC")
    ax.legend()

    # IC 累积图
    ax = axes[1]
    ic_cumsum = ic_series.cumsum()
    ax.plot(ic_cumsum.index, ic_cumsum.values, color="#3498db", linewidth=1.5)
    ax.fill_between(ic_cumsum.index, 0, ic_cumsum.values, alpha=0.2, color="#3498db")
    ax.set_title("IC 累积图")
    ax.set_ylabel("累积 IC")
    ax.axhline(y=0, color="black", linewidth=0.5)

    plt.tight_layout()
    return fig


def plot_group_returns(
    group_cum_ret: pd.DataFrame,
    title: str = "分组累积收益",
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """绘制分组累积收益曲线

    Parameters
    ----------
    group_cum_ret : pd.DataFrame
        分组累积收益
    title : str
        图表标题

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    cmap = plt.cm.RdYlGn
    n = len(group_cum_ret.columns)
    colors = [cmap(i / (n - 1)) for i in range(n)]

    for i, col in enumerate(group_cum_ret.columns):
        ax.plot(group_cum_ret.index, group_cum_ret[col], label=col, color=colors[i], linewidth=1.5)

    ax.set_title(title)
    ax.set_ylabel("累积净值")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_group_annual_returns(
    group_stats: pd.DataFrame,
    title: str = "分组年化收益",
    figsize: tuple = (10, 5),
) -> plt.Figure:
    """绘制分组年化收益柱状图

    Parameters
    ----------
    group_stats : pd.DataFrame
        分组统计（含 ann_return 列）
    title : str
        图表标题

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    values = group_stats["ann_return"].values
    x = range(len(values))
    colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in values]

    ax.bar(x, values * 100, color=colors, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(group_stats.index, rotation=0)
    ax.set_ylabel("年化收益率 (%)")
    ax.set_title(title)
    ax.axhline(y=0, color="black", linewidth=0.5)

    for i, v in enumerate(values):
        ax.text(i, v * 100 + 0.5, f"{v*100:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    return fig


def plot_nav(
    nav: pd.Series,
    benchmark_nav: pd.Series = None,
    title: str = "策略净值曲线",
    figsize: tuple = (14, 6),
) -> plt.Figure:
    """绘制策略净值曲线

    Parameters
    ----------
    nav : pd.Series
        策略净值
    benchmark_nav : pd.Series, optional
        基准净值
    title : str
        图表标题

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize, height_ratios=[3, 1], sharex=True)

    # 净值曲线
    ax = axes[0]
    ax.plot(nav.index, nav.values, label="策略净值", color="#3498db", linewidth=1.5)
    if benchmark_nav is not None:
        ax.plot(benchmark_nav.index, benchmark_nav.values, label="基准", color="#95a5a6", linewidth=1)
    ax.set_title(title)
    ax.set_ylabel("净值")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 回撤曲线
    ax = axes[1]
    peak = nav.cummax()
    drawdown = (nav - peak) / peak
    ax.fill_between(drawdown.index, 0, drawdown.values * 100, color="#e74c3c", alpha=0.5)
    ax.set_ylabel("回撤 (%)")
    ax.set_xlabel("日期")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "因子相关性矩阵",
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """绘制因子相关性热力图

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        相关性矩阵
    title : str
        图表标题

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_matrix.columns)))
    ax.set_yticks(range(len(corr_matrix.index)))
    ax.set_xticklabels(corr_matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr_matrix.index)

    # 在格子中标注数值
    for i in range(len(corr_matrix.index)):
        for j in range(len(corr_matrix.columns)):
            val = corr_matrix.iloc[i, j]
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_metrics_summary(
    metrics: dict,
    title: str = "绩效概览",
    figsize: tuple = (8, 4),
) -> plt.Figure:
    """绘制绩效指标摘要表格

    Parameters
    ----------
    metrics : dict
        绩效指标字典
    title : str
        标题

    Returns
    -------
    plt.Figure
    """
    display_items = {
        "年化收益": f"{metrics.get('ann_return', 0)*100:.2f}%",
        "年化波动": f"{metrics.get('ann_volatility', 0)*100:.2f}%",
        "夏普比率": f"{metrics.get('sharpe', 0):.3f}",
        "索提诺比率": f"{metrics.get('sortino', 0):.3f}",
        "卡尔马比率": f"{metrics.get('calmar', 0):.3f}",
        "最大回撤": f"{metrics.get('max_drawdown', 0)*100:.2f}%",
        "日胜率": f"{metrics.get('daily_win_rate', 0)*100:.1f}%",
        "月胜率": f"{metrics.get('monthly_win_rate', 0)*100:.1f}%",
        "平均换手率": f"{metrics.get('avg_turnover', 0)*100:.2f}%",
    }

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    table_data = list(display_items.items())
    table = ax.table(
        cellText=table_data,
        colLabels=["指标", "值"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    ax.set_title(title, fontsize=14, pad=20)

    plt.tight_layout()
    return fig
