"""期货特有因子

期限结构、持仓量等期货特有因子计算。
"""

import numpy as np
import pandas as pd


def open_interest_change(
    open_interest: pd.DataFrame,
    period: int = 1,
) -> pd.DataFrame:
    """持仓量变化率

    OI_change = OI_t / OI_{t-d} - 1

    Parameters
    ----------
    open_interest : pd.DataFrame
        持仓量，MultiIndex (date, symbol)
    period : int
        变化周期

    Returns
    -------
    pd.DataFrame
        持仓量变化率
    """
    return open_interest.groupby(level="symbol").pct_change(periods=period)


def oi_price_divergence(
    close: pd.DataFrame,
    open_interest: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """持仓量-价格背离

    价格上涨但持仓量下降（或反之）的程度

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    open_interest : pd.DataFrame
        持仓量
    period : int
        计算窗口

    Returns
    -------
    pd.DataFrame
        价格与持仓量变化的相关系数
    """
    ret = close.groupby(level="symbol").pct_change()
    oi_chg = open_interest.groupby(level="symbol").pct_change()

    combined = pd.concat([ret, oi_chg], axis=1)
    combined.columns = ["ret", "oi_chg"]

    def rolling_corr(group):
        return group["ret"].rolling(period).corr(group["oi_chg"])

    return combined.groupby(level="symbol").apply(rolling_corr).droplevel(0)


def ts_momentum(
    close: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """时序动量（用于期货 CTA 对比）

    仅基于品种自身历史信号，区别于截面动量。
    这里简单定义为：过去 N 日收益率的符号。

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    period : int
        回看周期

    Returns
    -------
    pd.DataFrame
        时序动量信号（+1/-1/0）
    """
    ret = close.groupby(level="symbol").pct_change(periods=period)
    return np.sign(ret)


def volume_momentum(
    volume: pd.DataFrame,
    period_short: int = 5,
    period_long: int = 20,
) -> pd.DataFrame:
    """成交量动量

    短期平均成交量 / 长期平均成交量 - 1
    高值表示近期交投活跃度提升

    Parameters
    ----------
    volume : pd.DataFrame
        成交量
    period_short : int
        短期窗口
    period_long : int
        长期窗口

    Returns
    -------
    pd.DataFrame
        成交量动量
    """
    short_avg = volume.groupby(level="symbol").rolling(period_short).mean().droplevel(0)
    long_avg = volume.groupby(level="symbol").rolling(period_long).mean().droplevel(0)
    long_avg = long_avg.replace(0, np.nan)
    return short_avg / long_avg - 1
