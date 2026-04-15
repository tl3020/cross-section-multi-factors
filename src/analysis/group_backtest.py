"""分组回测工具

因子分组回测（Quantile Sort）的完整实现。
"""

import numpy as np
import pandas as pd


def quantile_sort(
    factor: pd.DataFrame,
    n_groups: int = 5,
) -> pd.DataFrame:
    """截面分组

    每个截面（日期）按因子值分为 N 组

    Parameters
    ----------
    factor : pd.DataFrame
        因子值，MultiIndex (date, symbol)，单列
    n_groups : int
        分组数量

    Returns
    -------
    pd.DataFrame
        分组编号（1=最低分组, n_groups=最高分组）
    """
    def assign_groups(x):
        try:
            return pd.qcut(x, q=n_groups, labels=False, duplicates="drop") + 1
        except Exception:
            return pd.Series(np.nan, index=x.index)

    groups = factor.groupby(level="date").transform(assign_groups)
    return groups


def group_returns(
    factor: pd.DataFrame,
    forward_return: pd.DataFrame,
    n_groups: int = 5,
) -> pd.DataFrame:
    """计算分组收益

    Parameters
    ----------
    factor : pd.DataFrame
        因子值
    forward_return : pd.DataFrame
        未来收益率
    n_groups : int
        分组数

    Returns
    -------
    pd.DataFrame
        每组每期的平均收益，columns 为 group_1, ..., group_N
    """
    groups = quantile_sort(factor, n_groups)

    # 合并分组和收益
    combined = pd.concat([groups, forward_return], axis=1).dropna()
    combined.columns = ["group", "return"]

    # 每期每组的平均收益
    group_ret = (
        combined.groupby([combined.index.get_level_values("date"), "group"])["return"]
        .mean()
        .unstack("group")
    )
    group_ret.columns = [f"group_{int(c)}" for c in group_ret.columns]
    return group_ret


def group_cumulative_returns(
    group_ret: pd.DataFrame,
) -> pd.DataFrame:
    """计算分组累积收益

    Parameters
    ----------
    group_ret : pd.DataFrame
        分组收益（group_returns 的输出）

    Returns
    -------
    pd.DataFrame
        分组累积收益（净值曲线）
    """
    return (1 + group_ret).cumprod()


def long_short_return(
    group_ret: pd.DataFrame,
) -> pd.Series:
    """计算多空收益

    做多最高分组，做空最低分组

    Parameters
    ----------
    group_ret : pd.DataFrame
        分组收益

    Returns
    -------
    pd.Series
        多空收益序列
    """
    cols = sorted(group_ret.columns)
    top = group_ret[cols[-1]]
    bottom = group_ret[cols[0]]
    return top - bottom


def group_backtest_stats(
    group_ret: pd.DataFrame,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """分组回测统计指标

    Parameters
    ----------
    group_ret : pd.DataFrame
        分组收益
    periods_per_year : int
        年化因子

    Returns
    -------
    pd.DataFrame
        各分组的统计指标
    """
    stats_list = []

    for col in group_ret.columns:
        ret = group_ret[col].dropna()
        ann_ret = ret.mean() * periods_per_year
        ann_vol = ret.std() * np.sqrt(periods_per_year)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan

        # 累积净值
        nav = (1 + ret).cumprod()
        peak = nav.cummax()
        drawdown = (nav - peak) / peak
        max_dd = drawdown.min()

        stats_list.append({
            "group": col,
            "ann_return": ann_ret,
            "ann_volatility": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "win_rate": (ret > 0).mean(),
        })

    return pd.DataFrame(stats_list).set_index("group")


def factor_turnover(
    factor: pd.DataFrame,
    n_groups: int = 5,
    group_id: int = None,
) -> pd.Series:
    """计算因子换手率

    Parameters
    ----------
    factor : pd.DataFrame
        因子值
    n_groups : int
        分组数
    group_id : int, optional
        指定计算某一组的换手率，默认计算 Top 组

    Returns
    -------
    pd.Series
        每期换手率
    """
    groups = quantile_sort(factor, n_groups)

    if group_id is None:
        group_id = n_groups  # 默认最高分组

    dates = groups.index.get_level_values("date").unique().sort_values()
    turnover_list = []

    prev_members = None
    for date in dates:
        try:
            cross = groups.loc[date]
            current_members = set(
                cross[cross.iloc[:, 0] == group_id].index
                if isinstance(cross, pd.DataFrame)
                else cross[cross == group_id].index
            )

            if prev_members is not None and len(current_members) > 0:
                # 换手率 = 新进入成员数 / 平均持有成员数
                entered = current_members - prev_members
                avg_size = (len(current_members) + len(prev_members)) / 2
                if avg_size > 0:
                    turnover_list.append({"date": date, "turnover": len(entered) / avg_size})

            prev_members = current_members
        except Exception:
            continue

    if not turnover_list:
        return pd.Series(dtype=float)

    return pd.DataFrame(turnover_list).set_index("date")["turnover"]


def full_factor_test(
    factor: pd.DataFrame,
    forward_return: pd.DataFrame,
    n_groups: int = 5,
    ic_method: str = "rank",
) -> dict:
    """完整单因子检验

    一站式执行 IC 分析 + 分组回测 + 换手率分析

    Parameters
    ----------
    factor : pd.DataFrame
        因子值
    forward_return : pd.DataFrame
        未来收益率
    n_groups : int
        分组数
    ic_method : str
        IC 计算方法

    Returns
    -------
    dict
        包含所有分析结果:
        - ic_series: IC 时序
        - ic_stats: IC 统计指标
        - group_ret: 分组收益
        - group_cum_ret: 分组累积收益
        - ls_return: 多空收益
        - group_stats: 分组统计
        - turnover: 换手率序列
    """
    from .ic_analysis import calc_ic, calc_ic_stats

    ic = calc_ic(factor, forward_return, method=ic_method)
    ic_stats = calc_ic_stats(ic)
    g_ret = group_returns(factor, forward_return, n_groups)
    g_cum = group_cumulative_returns(g_ret)
    ls_ret = long_short_return(g_ret)
    g_stats = group_backtest_stats(g_ret)
    to = factor_turnover(factor, n_groups)

    return {
        "ic_series": ic,
        "ic_stats": ic_stats,
        "group_ret": g_ret,
        "group_cum_ret": g_cum,
        "ls_return": ls_ret,
        "group_stats": g_stats,
        "turnover": to,
    }
