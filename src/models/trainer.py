"""模型训练工具

Walk-Forward 验证、特征重要性分析、超参搜索等。
"""

import numpy as np
import pandas as pd
from typing import Callable


def walk_forward_split(
    dates: pd.DatetimeIndex,
    train_window: int = 500,
    val_window: int = 60,
    test_window: int = 60,
    step: int = 60,
    expanding: bool = False,
) -> list[dict]:
    """Walk-Forward 数据分割

    Parameters
    ----------
    dates : pd.DatetimeIndex
        所有日期（已排序）
    train_window : int
        训练窗口大小
    val_window : int
        验证窗口大小
    test_window : int
        测试窗口大小
    step : int
        滚动步长
    expanding : bool
        是否使用扩展窗口（训练集不断增大）

    Returns
    -------
    list[dict]
        每个 fold 的 {'train_dates', 'val_dates', 'test_dates'}
    """
    dates = dates.sort_values()
    n = len(dates)
    folds = []

    i = 0
    while True:
        if expanding:
            train_start = 0
        else:
            train_start = i * step

        train_end = train_start + train_window + i * step if expanding else train_start + train_window
        val_end = train_end + val_window
        test_end = val_end + test_window

        if test_end > n:
            break

        fold = {
            "train_dates": dates[train_start:train_end],
            "val_dates": dates[train_end:val_end],
            "test_dates": dates[val_end:test_end],
        }
        folds.append(fold)
        i += 1

    return folds


def walk_forward_train_predict(
    model_factory: Callable,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[dict],
) -> pd.Series:
    """Walk-Forward 训练和预测

    Parameters
    ----------
    model_factory : Callable
        返回 AlphaModel 实例的工厂函数
    X : pd.DataFrame
        特征矩阵，MultiIndex (date, symbol)
    y : pd.Series
        标签
    folds : list[dict]
        walk_forward_split 的输出

    Returns
    -------
    pd.Series
        测试集上的预测值拼接
    """
    all_predictions = []

    for fold in folds:
        train_mask = X.index.get_level_values("date").isin(fold["train_dates"])
        val_mask = X.index.get_level_values("date").isin(fold["val_dates"])
        test_mask = X.index.get_level_values("date").isin(fold["test_dates"])

        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[val_mask], y[val_mask]
        X_test = X[test_mask]

        if len(X_train) < 100 or len(X_test) == 0:
            continue

        model = model_factory()
        model.train(X_train, y_train, X_val, y_val)
        pred = model.predict(X_test)
        all_predictions.append(pred)

    if not all_predictions:
        return pd.Series(dtype=float, name="pred")

    return pd.concat(all_predictions)


def calc_feature_importance_stability(
    model_factory: Callable,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[dict],
) -> pd.DataFrame:
    """分析特征重要性的时序稳定性

    Parameters
    ----------
    model_factory : Callable
        返回具有 feature_importance() 方法的模型工厂
    X, y : 特征和标签
    folds : Walk-Forward folds

    Returns
    -------
    pd.DataFrame
        每个 fold 每个特征的重要性
    """
    importance_list = []

    for i, fold in enumerate(folds):
        train_mask = X.index.get_level_values("date").isin(fold["train_dates"])
        val_mask = X.index.get_level_values("date").isin(fold["val_dates"])

        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[val_mask], y[val_mask]

        model = model_factory()
        model.train(X_train, y_train, X_val, y_val)

        if hasattr(model, "feature_importance"):
            imp = model.feature_importance()
            imp.name = f"fold_{i}"
            importance_list.append(imp)

    if not importance_list:
        return pd.DataFrame()

    return pd.DataFrame(importance_list)


def purged_kfold_split(
    dates: pd.DatetimeIndex,
    n_splits: int = 5,
    embargo_pct: float = 0.01,
) -> list[dict]:
    """Purged K-Fold 交叉验证

    Parameters
    ----------
    dates : pd.DatetimeIndex
        所有日期
    n_splits : int
        折数
    embargo_pct : float
        禁止区间比例（训练集与测试集之间的缓冲）

    Returns
    -------
    list[dict]
        每个 fold 的 {'train_dates', 'test_dates'}
    """
    dates = dates.sort_values().unique()
    n = len(dates)
    embargo_size = max(1, int(n * embargo_pct))
    fold_size = n // n_splits

    folds = []
    for i in range(n_splits):
        test_start = i * fold_size
        test_end = min((i + 1) * fold_size, n)

        test_dates = dates[test_start:test_end]

        # 训练集：排除测试集 + embargo 区间
        purge_start = max(0, test_start - embargo_size)
        purge_end = min(n, test_end + embargo_size)
        train_mask = np.ones(n, dtype=bool)
        train_mask[purge_start:purge_end] = False
        train_dates = dates[train_mask]

        if len(train_dates) > 0 and len(test_dates) > 0:
            folds.append({
                "train_dates": pd.DatetimeIndex(train_dates),
                "test_dates": pd.DatetimeIndex(test_dates),
            })

    return folds
