"""IC 分析工具

Information Coefficient (IC) 相关的计算与分析。
"""

import numpy as np
import pandas as pd
from scipy import stats


def calc_ic(
    factor: pd.DataFrame,
    forward_return: pd.DataFrame,
    method: str = "rank",
) -> pd.Series:
    """计算逐期 IC（信息系数）

    IC_t = corr(f_{i,t}, r_{i,t+1})

    Parameters
    ----------
    factor : pd.DataFrame
        因子值，MultiIndex (date, symbol)，单列
    forward_return : pd.DataFrame
        未来收益率，MultiIndex (date, symbol)，单列
    method : str
        'pearson' 为 Pearson IC，'rank' 为 Rank IC（Spearman）

    Returns
    -------
    pd.Series
        每期的 IC 值，index 为日期
    """
    # 对齐数据
    aligned = pd.concat([factor, forward_return], axis=1).dropna()
    aligned.columns = ["factor", "return"]

    if method == "rank":
        corr_func = lambda x: x["factor"].corr(x["return"], method="spearman")
    else:
        corr_func = lambda x: x["factor"].corr(x["return"], method="pearson")

    ic_series = aligned.groupby(level="date").apply(corr_func)
    ic_series.name = "IC"
    return ic_series


def calc_ic_stats(ic_series: pd.Series) -> dict:
    """计算 IC 统计指标

    Parameters
    ----------
    ic_series : pd.Series
        逐期 IC 值

    Returns
    -------
    dict
        IC 统计指标字典
    """
    ic_clean = ic_series.dropna()

    if len(ic_clean) == 0:
        return {}

    ic_mean = ic_clean.mean()
    ic_std = ic_clean.std()
    icir = ic_mean / ic_std if ic_std > 0 else np.nan
    ic_t = ic_mean / (ic_std / np.sqrt(len(ic_clean))) if ic_std > 0 else np.nan

    # IC > 0 的比例（正向因子的胜率）
    ic_positive_ratio = (ic_clean > 0).mean()

    return {
        "IC_mean": ic_mean,
        "IC_std": ic_std,
        "ICIR": icir,
        "IC_t_stat": ic_t,
        "IC_positive_ratio": ic_positive_ratio,
        "IC_abs_mean": ic_clean.abs().mean(),
        "IC_skew": ic_clean.skew(),
        "IC_kurtosis": ic_clean.kurtosis(),
        "n_periods": len(ic_clean),
    }


def calc_ic_decay(
    factor: pd.DataFrame,
    close: pd.DataFrame,
    max_lag: int = 20,
    method: str = "rank",
) -> pd.DataFrame:
    """IC 衰减分析

    计算因子对不同预测期限 h 的 IC

    Parameters
    ----------
    factor : pd.DataFrame
        因子值
    close : pd.DataFrame
        收盘价（用于计算不同期限的未来收益）
    max_lag : int
        最大预测期限
    method : str
        IC 计算方法

    Returns
    -------
    pd.DataFrame
        各预测期限的 IC 统计，index 为 lag
    """
    results = []
    for lag in range(1, max_lag + 1):
        fwd_ret = close.groupby(level="symbol").pct_change(periods=lag).shift(-lag)
        ic = calc_ic(factor, fwd_ret, method=method)
        ic_stats = calc_ic_stats(ic)
        ic_stats["lag"] = lag
        results.append(ic_stats)

    return pd.DataFrame(results).set_index("lag")


def calc_forward_return(
    close: pd.DataFrame,
    period: int = 1,
) -> pd.DataFrame:
    """计算未来收益率

    r_{i,t+period} = close_{t+period} / close_t - 1

    注意：结果中 t 时刻的值是 t→t+period 的收益率，
    使用时需确保因子值在 t 时刻已知，不存在未来信息泄漏。

    Parameters
    ----------
    close : pd.DataFrame
        收盘价，MultiIndex (date, symbol)
    period : int
        未来收益期限

    Returns
    -------
    pd.DataFrame
        未来收益率
    """
    return close.groupby(level="symbol").pct_change(periods=period).shift(-period)


def calc_factor_correlation(
    factor_df: pd.DataFrame,
    method: str = "spearman",
) -> pd.DataFrame:
    """计算因子间截面相关性矩阵

    每期计算截面相关系数，然后取时序平均

    Parameters
    ----------
    factor_df : pd.DataFrame
        多列因子数据，MultiIndex (date, symbol)
    method : str
        相关系数方法

    Returns
    -------
    pd.DataFrame
        因子相关性矩阵
    """
    dates = factor_df.index.get_level_values("date").unique()
    corr_list = []

    for date in dates:
        try:
            cross = factor_df.loc[date]
            if len(cross) > 5:
                corr_list.append(cross.corr(method=method))
        except Exception:
            continue

    if not corr_list:
        return pd.DataFrame()

    # 取时序平均
    avg_corr = sum(corr_list) / len(corr_list)
    return avg_corr
