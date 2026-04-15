"""技术指标因子族

经典技术分析指标的因子化实现。
"""

import numpy as np
import pandas as pd


def rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """RSI（相对强弱指标）

    RSI = 100 * avg_gain / (avg_gain + avg_loss)
    值域 [0, 100]，>70 超买，<30 超卖

    Parameters
    ----------
    close : pd.DataFrame
        收盘价，MultiIndex (date, symbol)
    period : int
        计算周期

    Returns
    -------
    pd.DataFrame
        RSI 值
    """
    delta = close.groupby(level="symbol").diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.groupby(level="symbol").rolling(period).mean().droplevel(0)
    avg_loss = loss.groupby(level="symbol").rolling(period).mean().droplevel(0)

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd_histogram(
    close: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD 柱状图（MACD Histogram）

    MACD = EMA(fast) - EMA(slow)
    Signal = EMA(MACD, signal)
    Histogram = MACD - Signal

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    fast : int
        快线周期
    slow : int
        慢线周期
    signal : int
        信号线周期

    Returns
    -------
    pd.DataFrame
        MACD 柱状图值
    """
    ema_fast = close.groupby(level="symbol").transform(
        lambda x: x.ewm(span=fast, adjust=False).mean()
    )
    ema_slow = close.groupby(level="symbol").transform(
        lambda x: x.ewm(span=slow, adjust=False).mean()
    )
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.groupby(level="symbol").transform(
        lambda x: x.ewm(span=signal, adjust=False).mean()
    )
    return macd_line - signal_line


def bollinger_deviation(
    close: pd.DataFrame,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """布林带偏离度

    BB_dev = (close - middle) / (upper - lower)
    middle = SMA(period)
    upper = middle + num_std * std
    lower = middle - num_std * std

    值域约 [-0.5, 0.5]，正值表示价格偏向上轨

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    period : int
        均线周期
    num_std : float
        标准差倍数

    Returns
    -------
    pd.DataFrame
        布林带偏离度
    """
    middle = close.groupby(level="symbol").rolling(period).mean().droplevel(0)
    std = close.groupby(level="symbol").rolling(period).std().droplevel(0)

    upper = middle + num_std * std
    lower = middle - num_std * std
    band_width = upper - lower
    band_width = band_width.replace(0, np.nan)

    return (close - middle) / band_width


def atr(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    period: int = 14,
) -> pd.DataFrame:
    """ATR（平均真实波幅）

    TR = max(H-L, |H-C_{t-1}|, |L-C_{t-1}|)
    ATR = SMA(TR, period)

    归一化为 ATR / Close

    Parameters
    ----------
    high, low, close : pd.DataFrame
        价格数据
    period : int
        计算周期

    Returns
    -------
    pd.DataFrame
        归一化 ATR
    """
    prev_close = close.groupby(level="symbol").shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    tr = tr.to_frame(name=close.columns[0] if isinstance(close, pd.DataFrame) and len(close.columns) == 1 else "atr")

    atr_val = tr.groupby(level="symbol").rolling(period).mean().droplevel(0)

    # 归一化
    close_safe = close.replace(0, np.nan)
    return atr_val / close_safe
