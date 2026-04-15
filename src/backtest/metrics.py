"""绩效评估指标

策略回测的各类绩效指标计算。
"""

import numpy as np
import pandas as pd


def calc_performance_metrics(
    returns: pd.Series,
    risk_free_rate: float = 0.02,
    periods_per_year: int = 252,
) -> dict:
    """计算完整的绩效评估指标

    Parameters
    ----------
    returns : pd.Series
        日收益率序列
    risk_free_rate : float
        年化无风险利率
    periods_per_year : int
        年化因子

    Returns
    -------
    dict
        绩效指标字典
    """
    ret = returns.dropna()
    if len(ret) == 0:
        return {}

    daily_rf = risk_free_rate / periods_per_year

    # ---- 收益类 ----
    total_return = (1 + ret).prod() - 1
    ann_return = (1 + total_return) ** (periods_per_year / len(ret)) - 1
    avg_daily_return = ret.mean()

    # ---- 风险类 ----
    ann_vol = ret.std() * np.sqrt(periods_per_year)

    # 最大回撤
    nav = (1 + ret).cumprod()
    peak = nav.cummax()
    drawdown = (nav - peak) / peak
    max_dd = drawdown.min()
    # 最大回撤持续天数
    dd_end = drawdown.idxmin()
    dd_start = peak[:dd_end].idxmax() if dd_end is not pd.NaT else dd_end
    max_dd_duration = (dd_end - dd_start).days if hasattr(dd_end - dd_start, "days") else 0

    # 下行波动率
    downside_ret = ret[ret < daily_rf] - daily_rf
    downside_vol = downside_ret.std() * np.sqrt(periods_per_year) if len(downside_ret) > 0 else 0

    # VaR / CVaR (95%)
    var_95 = ret.quantile(0.05)
    cvar_95 = ret[ret <= var_95].mean() if len(ret[ret <= var_95]) > 0 else var_95

    # ---- 风险调整收益 ----
    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else np.nan
    sortino = (ann_return - risk_free_rate) / downside_vol if downside_vol > 0 else np.nan
    calmar = ann_return / abs(max_dd) if max_dd != 0 else np.nan

    # ---- 胜率 ----
    win_rate = (ret > 0).mean()
    # 月度胜率
    monthly_ret = (1 + ret).resample("M").prod() - 1
    monthly_win_rate = (monthly_ret > 0).mean()

    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_dd,
        "max_dd_duration_days": max_dd_duration,
        "downside_vol": downside_vol,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "daily_win_rate": win_rate,
        "monthly_win_rate": monthly_win_rate,
        "trading_days": len(ret),
        "avg_daily_return": avg_daily_return,
    }


def calc_annual_returns(returns: pd.Series) -> pd.Series:
    """计算分年度收益率

    Parameters
    ----------
    returns : pd.Series
        日收益率

    Returns
    -------
    pd.Series
        各年度收益率
    """
    return (1 + returns).resample("Y").prod() - 1


def calc_monthly_returns(returns: pd.Series) -> pd.DataFrame:
    """计算月度收益率矩阵

    Parameters
    ----------
    returns : pd.Series
        日收益率

    Returns
    -------
    pd.DataFrame
        行为年份，列为月份的月度收益率矩阵
    """
    monthly = (1 + returns).resample("M").prod() - 1
    table = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "return": monthly.values,
    })
    return table.pivot(index="year", columns="month", values="return")


def calc_rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    risk_free_rate: float = 0.02,
) -> pd.Series:
    """滚动夏普比率

    Parameters
    ----------
    returns : pd.Series
        日收益率
    window : int
        滚动窗口
    risk_free_rate : float
        年化无风险利率

    Returns
    -------
    pd.Series
        滚动夏普比率
    """
    daily_rf = risk_free_rate / 252
    excess = returns - daily_rf
    rolling_mean = excess.rolling(window).mean()
    rolling_std = excess.rolling(window).std()
    return (rolling_mean / rolling_std) * np.sqrt(252)
