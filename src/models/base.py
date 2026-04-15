"""ML 模型基类

AlphaModel 统一接口：init_model / train / predict / evaluate
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from pathlib import Path
import pickle


class AlphaModel(ABC):
    """Alpha 预测模型基类

    所有 ML 模型继承此基类，统一接口规范。

    Parameters
    ----------
    name : str
        模型名称
    params : dict
        模型超参数
    """

    def __init__(self, name: str = "base", params: dict = None):
        self.name = name
        self.params = params or {}
        self.model = None
        self.is_trained = False
        self.feature_names = None

    @abstractmethod
    def init_model(self):
        """初始化模型结构"""
        pass

    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: pd.DataFrame = None, y_val: pd.Series = None):
        """训练模型

        Parameters
        ----------
        X_train : pd.DataFrame
            训练特征，columns 为因子名
        y_train : pd.Series
            训练标签（前瞻收益/排序）
        X_val : pd.DataFrame, optional
            验证集特征
        y_val : pd.Series, optional
            验证集标签
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """预测

        Parameters
        ----------
        X : pd.DataFrame
            特征矩阵

        Returns
        -------
        pd.Series
            预测值
        """
        pass

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """评估模型

        Parameters
        ----------
        X : pd.DataFrame
            特征
        y : pd.Series
            真实标签

        Returns
        -------
        dict
            评估指标 (ic, rank_ic, mse)
        """
        from scipy import stats

        pred = self.predict(X)
        aligned = pd.DataFrame({"pred": pred, "actual": y}).dropna()
        if len(aligned) < 10:
            return {"ic": np.nan, "rank_ic": np.nan, "mse": np.nan}

        ic = aligned["pred"].corr(aligned["actual"])
        rank_ic = aligned["pred"].corr(aligned["actual"], method="spearman")
        mse = ((aligned["pred"] - aligned["actual"]) ** 2).mean()

        return {"ic": ic, "rank_ic": rank_ic, "mse": mse}

    def save(self, path: str):
        """保存模型"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "params": self.params,
                         "name": self.name, "feature_names": self.feature_names}, f)

    def load(self, path: str):
        """加载模型"""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.params = data["params"]
        self.name = data["name"]
        self.feature_names = data.get("feature_names")
        self.is_trained = True
