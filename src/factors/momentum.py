"""动量因子族

基于价格动量的各类因子计算。
"""

import numpy as np
import pandas as pd


def momentum(close: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """简单动量因子

    MOM_d = P_t / P_{t-d} - 1

    Parameters
    ----------
    close : pd.DataFrame
        收盘价，MultiIndex (date, symbol)，单列 'close'
    period : int
        回看天数

    Returns
    -------
    pd.DataFrame
        动量因子值
    """
    return close.groupby(level="symbol").pct_change(periods=period)


def momentum_multi_periods(
    close: pd.DataFrame,
    periods: list[int] = None,
) -> pd.DataFrame:
    """多周期动量因子

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    periods : list[int]
        多个回看周期

    Returns
    -------
    pd.DataFrame
        多列动量因子 (mom_1, mom_5, mom_10, ...)
    """
    if periods is None:
        periods = [1, 5, 10, 20, 60]

    result = pd.DataFrame(index=close.index)
    for p in periods:
        result[f"mom_{p}"] = momentum(close, period=p).iloc[:, 0]

    return result


def path_momentum(
    close: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """路径动量

    衡量趋势的平滑程度：终点收益 / 路径累计绝对收益
    值接近 1 表示趋势平滑，接近 0 表示路径曲折

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    period : int
        回看天数

    Returns
    -------
    pd.DataFrame
        路径动量因子
    """
    ret = close.groupby(level="symbol").pct_change()
    endpoint_ret = close.groupby(level="symbol").pct_change(periods=period)
    abs_sum_ret = ret.abs().groupby(level="symbol").rolling(period).sum().droplevel(0)

    # 避免除零
    abs_sum_ret = abs_sum_ret.replace(0, np.nan)
    return endpoint_ret / abs_sum_ret


def reversal(close: pd.DataFrame, period: int = 5) -> pd.DataFrame:
    """反转因子（短期反转）

    短期负动量：过去 N 天收益率取反

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    period : int
        回看天数

    Returns
    -------
    pd.DataFrame
        反转因子值（值越大表示过去跌幅越大，预期未来反弹）
    """
    return -momentum(close, period=period)
