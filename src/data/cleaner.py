"""数据清洗与预处理

因子数据的缺失值处理、异常值处理、标准化、中性化。
"""

import numpy as np
import pandas as pd


# ============================================================
# 缺失值处理
# ============================================================

def fill_missing(
    df: pd.DataFrame,
    method: str = "ffill",
    limit: int = 5,
) -> pd.DataFrame:
    """处理缺失值

    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex (date, symbol) 的因子数据
    method : str
        填充方法: 'ffill'(前值填充), 'cross_mean'(截面均值), 'zero'
    limit : int
        最大连续填充次数

    Returns
    -------
    pd.DataFrame
        填充后的数据
    """
    result = df.copy()

    if method == "ffill":
        # 按品种前值填充
        result = result.groupby(level="symbol").ffill(limit=limit)
    elif method == "cross_mean":
        # 截面均值填充
        cross_mean = result.groupby(level="date").transform("mean")
        result = result.fillna(cross_mean)
    elif method == "zero":
        result = result.fillna(0)

    return result


def check_missing_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """检查每列的缺失比例

    Parameters
    ----------
    df : pd.DataFrame
        待检查的数据

    Returns
    -------
    pd.DataFrame
        每列的缺失统计：缺失数量、缺失比例
    """
    stats = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_ratio": df.isna().mean(),
        "total_count": len(df),
    })
    return stats.sort_values("missing_ratio", ascending=False)


# ============================================================
# 异常值处理
# ============================================================

def winsorize(
    series: pd.Series,
    method: str = "mad",
    n: float = 3.0,
) -> pd.Series:
    """单列缩尾处理（截面内操作）

    Parameters
    ----------
    series : pd.Series
        单个因子的值（一个截面）
    method : str
        异常值检测方法: 'mad'(中位数绝对偏差), 'sigma'(标准差), 'quantile'(分位数)
    n : float
        阈值倍数（mad/sigma 方法）或分位数（quantile 方法用 0-0.5）

    Returns
    -------
    pd.Series
        缩尾后的数据
    """
    s = series.copy()

    if method == "mad":
        median = s.median()
        mad = (s - median).abs().median()
        # MAD 与标准差的关系：σ ≈ 1.4826 * MAD
        upper = median + n * 1.4826 * mad
        lower = median - n * 1.4826 * mad
    elif method == "sigma":
        mean = s.mean()
        std = s.std()
        upper = mean + n * std
        lower = mean - n * std
    elif method == "quantile":
        lower = s.quantile(n)
        upper = s.quantile(1 - n)
    else:
        raise ValueError(f"Unknown method: {method}")

    return s.clip(lower=lower, upper=upper)


def winsorize_cross_section(
    df: pd.DataFrame,
    method: str = "mad",
    n: float = 3.0,
) -> pd.DataFrame:
    """截面缩尾处理

    对每个截面（日期）分别进行缩尾处理。

    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex (date, symbol) 的因子数据
    method : str
        异常值检测方法
    n : float
        阈值参数

    Returns
    -------
    pd.DataFrame
        缩尾后的数据
    """
    return df.groupby(level="date").transform(
        lambda x: winsorize(x, method=method, n=n)
    )


# ============================================================
# 标准化
# ============================================================

def zscore_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """截面 Z-Score 标准化

    每个截面（日期）内做 Z-Score：z = (x - mean) / std

    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex (date, symbol) 的因子数据

    Returns
    -------
    pd.DataFrame
        标准化后的数据
    """
    grouped = df.groupby(level="date")
    mean = grouped.transform("mean")
    std = grouped.transform("std")
    # 避免除零
    std = std.replace(0, np.nan)
    return (df - mean) / std


def rank_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """截面 Rank 标准化

    每个截面内做排名，映射到 [0, 1]

    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex (date, symbol) 的因子数据

    Returns
    -------
    pd.DataFrame
        排名标准化后的数据（0到1之间）
    """
    return df.groupby(level="date").rank(pct=True)


# ============================================================
# 中性化
# ============================================================

def neutralize(
    factor_df: pd.DataFrame,
    neutralize_df: pd.DataFrame,
) -> pd.DataFrame:
    """因子中性化（截面回归法）

    通过截面回归剔除 neutralize_df 中各列的影响。
    residual = factor - β * neutralize_factors

    Parameters
    ----------
    factor_df : pd.DataFrame
        待中性化的因子数据，MultiIndex (date, symbol)，单列或多列
    neutralize_df : pd.DataFrame
        用于中性化的因子（如市值、行业哑变量），MultiIndex (date, symbol)

    Returns
    -------
    pd.DataFrame
        中性化后的因子残差
    """
    from numpy.linalg import lstsq

    result = factor_df.copy() * np.nan
    dates = factor_df.index.get_level_values("date").unique()

    for date in dates:
        try:
            y = factor_df.loc[date].values
            X = neutralize_df.loc[date].values

            if len(y.shape) == 1:
                y = y.reshape(-1, 1)

            # 添加截距项
            X_with_const = np.column_stack([np.ones(len(X)), X])

            # 最小二乘回归
            beta, _, _, _ = lstsq(X_with_const, y, rcond=None)
            y_hat = X_with_const @ beta
            residual = y - y_hat

            result.loc[date] = residual.squeeze()
        except Exception:
            continue

    return result


# ============================================================
# 完整预处理流水线
# ============================================================

def preprocess_factor(
    df: pd.DataFrame,
    fill_method: str = "ffill",
    winsorize_method: str = "mad",
    winsorize_n: float = 3.0,
    standardize_method: str = "zscore",
    neutralize_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """因子预处理完整流水线

    执行顺序：缺失值填充 → 异常值缩尾 → 中性化（可选） → 标准化

    Parameters
    ----------
    df : pd.DataFrame
        原始因子数据，MultiIndex (date, symbol)
    fill_method : str
        缺失值填充方法
    winsorize_method : str
        缩尾方法
    winsorize_n : float
        缩尾阈值
    standardize_method : str
        标准化方法: 'zscore' or 'rank'
    neutralize_df : pd.DataFrame, optional
        中性化因子（如不需要则为 None）

    Returns
    -------
    pd.DataFrame
        预处理后的因子数据
    """
    # Step 1: 缺失值填充
    result = fill_missing(df, method=fill_method)

    # Step 2: 异常值缩尾
    result = winsorize_cross_section(result, method=winsorize_method, n=winsorize_n)

    # Step 3: 中性化（可选）
    if neutralize_df is not None:
        result = neutralize(result, neutralize_df)

    # Step 4: 标准化
    if standardize_method == "zscore":
        result = zscore_cross_section(result)
    elif standardize_method == "rank":
        result = rank_cross_section(result)

    return result
