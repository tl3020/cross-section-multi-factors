"""特征工程工具

面向 ML 模型的因子特征构建与处理。
"""

import numpy as np
import pandas as pd


def build_feature_matrix(
    close: pd.DataFrame,
    high: pd.DataFrame = None,
    low: pd.DataFrame = None,
    open_: pd.DataFrame = None,
    volume: pd.DataFrame = None,
    oi: pd.DataFrame = None,
    turnover: pd.DataFrame = None,
) -> pd.DataFrame:
    """批量构建因子特征矩阵

    Parameters
    ----------
    close, high, low, open_, volume, oi, turnover : pd.DataFrame
        行情数据，MultiIndex (date, symbol)

    Returns
    -------
    pd.DataFrame
        多列因子特征矩阵
    """
    from ..factors.momentum import momentum, path_momentum
    from ..factors.volatility import realized_volatility, parkinson_volatility
    from ..factors.liquidity import amihud_illiquidity, volume_change
    from ..factors.futures_specific import open_interest_change, ts_momentum
    from ..factors.technical import rsi, macd_histogram, bollinger_deviation, atr

    features = {}

    # 多周期动量
    for p in [1, 5, 10, 20, 60]:
        features[f"mom_{p}"] = momentum(close, period=p).iloc[:, 0]
    features["path_mom_20"] = path_momentum(close, period=20).iloc[:, 0]

    # 多周期波动率
    for p in [10, 20, 60]:
        features[f"rv_{p}"] = realized_volatility(close, period=p).iloc[:, 0]
    if high is not None and low is not None:
        features["parkinson_20"] = parkinson_volatility(high, low, period=20).iloc[:, 0]

    # 流动性
    if volume is not None:
        features["vol_chg_20"] = volume_change(volume, period=20).iloc[:, 0]
    amihud_input = turnover if turnover is not None else volume
    if amihud_input is not None:
        features["amihud_20"] = amihud_illiquidity(close, amihud_input, period=20).iloc[:, 0]

    # 期货特有
    if oi is not None:
        features["oi_chg_20"] = open_interest_change(oi, period=20).iloc[:, 0]

    # 技术指标
    features["rsi_14"] = rsi(close, period=14).iloc[:, 0]
    features["macd"] = macd_histogram(close).iloc[:, 0]
    features["bb_dev_20"] = bollinger_deviation(close, period=20).iloc[:, 0]
    if high is not None and low is not None:
        features["atr_14"] = atr(high, low, close, period=14).iloc[:, 0]

    # 衍生特征：动量差（中期vs短期）
    if "mom_20" in features and "mom_5" in features:
        features["mom_diff_20_5"] = features["mom_20"] - features["mom_5"]
    if "mom_60" in features and "mom_20" in features:
        features["mom_diff_60_20"] = features["mom_60"] - features["mom_20"]

    # 波动率变化
    if "rv_20" in features and "rv_60" in features:
        features["rv_change"] = features["rv_20"] - features["rv_60"]

    return pd.DataFrame(features)


def build_label(
    close: pd.DataFrame,
    period: int = 5,
    label_type: str = "return",
    n_classes: int = 3,
) -> pd.Series:
    """构建 ML 训练标签

    Parameters
    ----------
    close : pd.DataFrame
        收盘价
    period : int
        前瞻周期
    label_type : str
        'return': 原始收益率
        'rank': 截面排名百分位
        'class': 分类标签 (0, 1, ..., n_classes-1)
    n_classes : int
        分类标签类数

    Returns
    -------
    pd.Series
        标签
    """
    # 前瞻收益
    fwd_ret = close.groupby(level="symbol").pct_change(periods=period).shift(-period)
    fwd_ret = fwd_ret.iloc[:, 0]

    if label_type == "return":
        return fwd_ret

    elif label_type == "rank":
        # 截面排名百分位
        return fwd_ret.groupby(level="date").rank(pct=True)

    elif label_type == "class":
        # 截面分位数分类
        def classify(x):
            try:
                return pd.qcut(x, q=n_classes, labels=range(n_classes)).astype(float)
            except ValueError:
                return pd.Series(np.nan, index=x.index)
        return fwd_ret.groupby(level="date").transform(classify)

    return fwd_ret


def preprocess_features_for_ml(
    features: pd.DataFrame,
    label: pd.Series,
    fill_method: str = "median",
) -> tuple[pd.DataFrame, pd.Series]:
    """ML 预处理：特征填充 + 对齐标签 + 去除全 NaN 行

    Parameters
    ----------
    features : pd.DataFrame
        特征矩阵
    label : pd.Series
        标签
    fill_method : str
        缺失值填充方式: 'median' (截面中位数) / 'zero'

    Returns
    -------
    tuple
        (cleaned_features, cleaned_label)
    """
    # 对齐
    aligned = features.join(pd.DataFrame({"_label": label}), how="inner")
    label_clean = aligned.pop("_label")

    # 去除标签为 NaN 的行
    valid_mask = label_clean.notna()
    aligned = aligned[valid_mask]
    label_clean = label_clean[valid_mask]

    # 截面填充
    if fill_method == "median":
        aligned = aligned.groupby(level="date").transform(
            lambda x: x.fillna(x.median())
        )
    elif fill_method == "zero":
        aligned = aligned.fillna(0)

    # 去除仍有 NaN 的行
    valid = aligned.notna().all(axis=1)
    return aligned[valid], label_clean[valid]
