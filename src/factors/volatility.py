"""波动率因子族

基于价格波动率的各类因子计算。
"""

import numpy as np
import pandas as pd


def realized_volatility(
    close: pd.DataFrame,
    period: int = 20,
    annualize: bool = True,
) -> pd.DataFrame:
    """已实现波动率

    RV = sqrt(252/d * sum(r_i^2))

    Parameters
    ----------
    close : pd.DataFrame
        收盘价，MultiIndex (date, symbol)
    period : int
        计算窗口天数
    annualize : bool
        是否年化

    Returns
    -------
    pd.DataFrame
        已实现波动率
    """
    ret = close.groupby(level="symbol").pct_change()
    ret_sq = ret ** 2
    rv = ret_sq.groupby(level="symbol").rolling(period).mean().droplevel(0)

    if annualize:
        return np.sqrt(rv * 252)
    return np.sqrt(rv)


def parkinson_volatility(
    high: pd.DataFrame,
    low: pd.DataFrame,
    period: int = 20,
    annualize: bool = True,
) -> pd.DataFrame:
    """Parkinson 波动率

    基于日内高低价估计波动率，比收盘价收益率更有效。
    PK = sqrt(1/(4*ln2) * mean((ln(H/L))^2))

    Parameters
    ----------
    high : pd.DataFrame
        最高价，MultiIndex (date, symbol)
    low : pd.DataFrame
        最低价，MultiIndex (date, symbol)
    period : int
        计算窗口天数
    annualize : bool
        是否年化

    Returns
    -------
    pd.DataFrame
        Parkinson 波动率
    """
    hl_ratio = np.log(high / low)
    hl_sq = hl_ratio ** 2
    pk_var = hl_sq.groupby(level="symbol").rolling(period).mean().droplevel(0)
    pk_var = pk_var / (4 * np.log(2))

    if annualize:
        return np.sqrt(pk_var * 252)
    return np.sqrt(pk_var)


def garman_klass_volatility(
    open_price: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    period: int = 20,
    annualize: bool = True,
) -> pd.DataFrame:
    """Garman-Klass 波动率

    融合开高低收四个价格，比 Parkinson 更高效。
    GK = 0.5 * (ln(H/L))^2 - (2*ln2-1) * (ln(C/O))^2

    Parameters
    ----------
    open_price, high, low, close : pd.DataFrame
        OHLC 价格，MultiIndex (date, symbol)
    period : int
        计算窗口天数
    annualize : bool
        是否年化

    Returns
    -------
    pd.DataFrame
        Garman-Klass 波动率
    """
    term1 = 0.5 * (np.log(high / low)) ** 2
    term2 = (2 * np.log(2) - 1) * (np.log(close / open_price)) ** 2
    gk_var = (term1 - term2).groupby(level="symbol").rolling(period).mean().droplevel(0)

    if annualize:
        return np.sqrt(gk_var.clip(lower=0) * 252)
    return np.sqrt(gk_var.clip(lower=0))


def volatility_multi_periods(
    close: pd.DataFrame,
    periods: list[int] = None,
) -> pd.DataFrame:
    """多周期已实现波动率

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    periods : list[int]
        多个计算窗口

    Returns
    -------
    pd.DataFrame
        多列波动率因子
    """
    if periods is None:
        periods = [5, 10, 20, 60]

    result = pd.DataFrame(index=close.index)
    for p in periods:
        result[f"vol_{p}"] = realized_volatility(close, period=p).iloc[:, 0]

    return result


def daily_range(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """平均日内振幅

    ATR_normalized = mean(H - L) / C

    Parameters
    ----------
    high, low, close : pd.DataFrame
        价格数据
    period : int
        计算窗口

    Returns
    -------
    pd.DataFrame
        归一化平均日内振幅
    """
    atr = (high - low) / close
    return atr.groupby(level="symbol").rolling(period).mean().droplevel(0)
