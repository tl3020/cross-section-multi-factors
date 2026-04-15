"""因子合成方法

多因子合成为综合信号的各类方法实现。
"""

import numpy as np
import pandas as pd


def equal_weight(factor_df: pd.DataFrame) -> pd.Series:
    """等权合成

    S_i = (1/K) * Σ z_{ik}
    所有因子标准化后简单等权平均

    Parameters
    ----------
    factor_df : pd.DataFrame
        多列因子值（已标准化），MultiIndex (date, symbol)

    Returns
    -------
    pd.Series
        综合得分
    """
    return factor_df.mean(axis=1)


def ic_weighted(
    factor_df: pd.DataFrame,
    ic_values: pd.Series,
) -> pd.Series:
    """固定 IC 加权合成

    S_i = Σ IC_k * z_{ik}

    Parameters
    ----------
    factor_df : pd.DataFrame
        多列因子值（已标准化），列名需与 ic_values 的 index 匹配
    ic_values : pd.Series
        每个因子的 IC 均值，index 为因子名

    Returns
    -------
    pd.Series
        综合得分
    """
    # 对齐因子名
    common_factors = factor_df.columns.intersection(ic_values.index)
    weights = ic_values[common_factors]
    # 归一化权重
    weights = weights / weights.abs().sum()
    return (factor_df[common_factors] * weights).sum(axis=1)


def rolling_ic_weighted(
    factor_df: pd.DataFrame,
    forward_return: pd.DataFrame,
    window: int = 60,
    ic_method: str = "rank",
) -> pd.Series:
    """滚动 IC 加权合成

    使用近 N 期的滚动 IC 均值作为动态权重

    Parameters
    ----------
    factor_df : pd.DataFrame
        多列因子值（已标准化）
    forward_return : pd.DataFrame
        未来收益率，单列
    window : int
        滚动窗口
    ic_method : str
        IC 计算方法

    Returns
    -------
    pd.Series
        综合得分
    """
    from ..analysis.ic_analysis import calc_ic

    dates = factor_df.index.get_level_values("date").unique().sort_values()
    result = pd.Series(np.nan, index=factor_df.index, name="score")

    # 预计算每个因子的逐期 IC
    ic_dict = {}
    for col in factor_df.columns:
        ic_dict[col] = calc_ic(factor_df[[col]], forward_return, method=ic_method)

    ic_df = pd.DataFrame(ic_dict)

    for i, date in enumerate(dates):
        if i < window:
            continue

        # 过去 window 期的 IC 均值作为权重
        lookback_dates = dates[max(0, i - window):i]
        ic_window = ic_df.loc[ic_df.index.isin(lookback_dates)]
        weights = ic_window.mean()

        # 归一化
        w_sum = weights.abs().sum()
        if w_sum > 0:
            weights = weights / w_sum

        # 应用权重
        try:
            cross_factor = factor_df.loc[date]
            score = (cross_factor * weights).sum(axis=1)
            result.loc[date] = score.values
        except Exception:
            continue

    return result


def halflife_ic_weighted(
    factor_df: pd.DataFrame,
    forward_return: pd.DataFrame,
    halflife: int = 20,
    window: int = 60,
    ic_method: str = "rank",
) -> pd.Series:
    """半衰期 IC 加权合成

    近期 IC 赋予更高权重：w_k = Σ λ^(N-τ) * IC_{k,τ}
    其中 λ = 2^(-1/halflife)

    Parameters
    ----------
    factor_df : pd.DataFrame
        多列因子值
    forward_return : pd.DataFrame
        未来收益率
    halflife : int
        半衰期
    window : int
        查看窗口
    ic_method : str
        IC 计算方法

    Returns
    -------
    pd.Series
        综合得分
    """
    from ..analysis.ic_analysis import calc_ic

    decay = 2 ** (-1.0 / halflife)
    dates = factor_df.index.get_level_values("date").unique().sort_values()
    result = pd.Series(np.nan, index=factor_df.index, name="score")

    # 预计算 IC
    ic_dict = {}
    for col in factor_df.columns:
        ic_dict[col] = calc_ic(factor_df[[col]], forward_return, method=ic_method)
    ic_df = pd.DataFrame(ic_dict)

    for i, date in enumerate(dates):
        if i < window:
            continue

        lookback_dates = dates[max(0, i - window):i]
        ic_window = ic_df.loc[ic_df.index.isin(lookback_dates)]

        # 指数衰减权重
        n = len(ic_window)
        time_weights = np.array([decay ** (n - 1 - j) for j in range(n)])
        time_weights /= time_weights.sum()

        # 加权 IC
        weighted_ic = (ic_window.values * time_weights[:, None]).sum(axis=0)
        weights = pd.Series(weighted_ic, index=ic_window.columns)

        w_sum = weights.abs().sum()
        if w_sum > 0:
            weights = weights / w_sum

        try:
            cross_factor = factor_df.loc[date]
            score = (cross_factor * weights).sum(axis=1)
            result.loc[date] = score.values
        except Exception:
            continue

    return result


def max_icir_optimization(
    factor_df: pd.DataFrame,
    forward_return: pd.DataFrame,
    window: int = 120,
    ic_method: str = "rank",
    shrinkage: float = 0.5,
) -> pd.Series:
    """最大化 ICIR 优化合成

    类 Markowitz: w* = Σ_IC^{-1} * IC_mean
    使用收缩估计器稳定协方差矩阵

    Parameters
    ----------
    factor_df : pd.DataFrame
        多列因子值
    forward_return : pd.DataFrame
        未来收益率
    window : int
        滚动窗口
    ic_method : str
        IC 计算方法
    shrinkage : float
        收缩系数 (0=不收缩, 1=完全收缩到对角)

    Returns
    -------
    pd.Series
        综合得分
    """
    from ..analysis.ic_analysis import calc_ic

    dates = factor_df.index.get_level_values("date").unique().sort_values()
    result = pd.Series(np.nan, index=factor_df.index, name="score")

    ic_dict = {}
    for col in factor_df.columns:
        ic_dict[col] = calc_ic(factor_df[[col]], forward_return, method=ic_method)
    ic_df = pd.DataFrame(ic_dict)

    for i, date in enumerate(dates):
        if i < window:
            continue

        lookback_dates = dates[max(0, i - window):i]
        ic_window = ic_df.loc[ic_df.index.isin(lookback_dates)].dropna()

        if len(ic_window) < 20:
            continue

        ic_mean = ic_window.mean().values
        ic_cov = ic_window.cov().values

        # Ledoit-Wolf 收缩
        diag = np.diag(np.diag(ic_cov))
        ic_cov_shrunk = (1 - shrinkage) * ic_cov + shrinkage * diag

        try:
            inv_cov = np.linalg.inv(ic_cov_shrunk)
            weights = inv_cov @ ic_mean
            weights = pd.Series(weights, index=ic_window.columns)

            w_sum = weights.abs().sum()
            if w_sum > 0:
                weights = weights / w_sum

            cross_factor = factor_df.loc[date]
            score = (cross_factor * weights).sum(axis=1)
            result.loc[date] = score.values
        except Exception:
            continue

    return result
