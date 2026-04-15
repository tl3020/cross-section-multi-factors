"""流动性因子族

基于成交量和流动性的各类因子计算。
"""

import numpy as np
import pandas as pd


def volume_change(
    volume: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """成交量变化率

    当前成交量 / 过去 N 天平均成交量 - 1

    Parameters
    ----------
    volume : pd.DataFrame
        成交量，MultiIndex (date, symbol)
    period : int
        基准计算窗口

    Returns
    -------
    pd.DataFrame
        成交量变化率
    """
    avg_vol = volume.groupby(level="symbol").rolling(period).mean().droplevel(0)
    avg_vol = avg_vol.replace(0, np.nan)
    return volume / avg_vol - 1


def amihud_illiquidity(
    close: pd.DataFrame,
    turnover: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """Amihud 非流动性指标

    ILLIQ = mean(|r_i| / V_i)
    r_i 为日收益率，V_i 为日成交金额

    值越大说明流动性越差（单位成交金额引起的价格变动越大）

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    turnover : pd.DataFrame
        成交金额
    period : int
        计算窗口

    Returns
    -------
    pd.DataFrame
        Amihud 非流动性指标（取对数减少极端值影响）
    """
    ret = close.groupby(level="symbol").pct_change().abs()
    turnover_safe = turnover.replace(0, np.nan)
    illiq = ret / turnover_safe
    avg_illiq = illiq.groupby(level="symbol").rolling(period).mean().droplevel(0)
    # 取对数平滑分布
    return np.log1p(avg_illiq * 1e8)


def turnover_rate(
    volume: pd.DataFrame,
    open_interest: pd.DataFrame,
) -> pd.DataFrame:
    """换手率

    turnover = volume / open_interest

    Parameters
    ----------
    volume : pd.DataFrame
        成交量
    open_interest : pd.DataFrame
        持仓量

    Returns
    -------
    pd.DataFrame
        换手率
    """
    oi_safe = open_interest.replace(0, np.nan)
    return volume / oi_safe


def turnover_rate_change(
    volume: pd.DataFrame,
    open_interest: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """换手率变化

    当前换手率 / 过去 N 天平均换手率 - 1

    Parameters
    ----------
    volume : pd.DataFrame
        成交量
    open_interest : pd.DataFrame
        持仓量
    period : int
        基准窗口

    Returns
    -------
    pd.DataFrame
        换手率变化
    """
    tr = turnover_rate(volume, open_interest)
    avg_tr = tr.groupby(level="symbol").rolling(period).mean().droplevel(0)
    avg_tr = avg_tr.replace(0, np.nan)
    return tr / avg_tr - 1


def volume_price_divergence(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """量价背离因子

    价格变化方向与成交量变化方向的相关性
    负相关（量价背离）可能预示趋势反转

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    volume : pd.DataFrame
        成交量
    period : int
        计算窗口

    Returns
    -------
    pd.DataFrame
        量价相关系数
    """
    ret = close.groupby(level="symbol").pct_change()
    vol_change = volume.groupby(level="symbol").pct_change()

    # 滚动相关系数
    combined = pd.concat([ret, vol_change], axis=1)
    combined.columns = ["ret", "vol_chg"]

    def rolling_corr(group):
        return group["ret"].rolling(period).corr(group["vol_chg"])

    return combined.groupby(level="symbol").apply(rolling_corr).droplevel(0)
