"""线性模型

Ridge / Lasso / ElasticNet 回归模型实现。
"""

import numpy as np
import pandas as pd
from .base import AlphaModel


class RidgeModel(AlphaModel):
    """Ridge 回归模型

    L2 正则化线性回归：min ||y - Xβ||² + α||β||₂²

    Parameters
    ----------
    alpha : float
        正则化强度，默认 1.0
    """

    def __init__(self, alpha: float = 1.0, **kwargs):
        super().__init__(name="ridge", params={"alpha": alpha, **kwargs})

    def init_model(self):
        from sklearn.linear_model import Ridge
        self.model = Ridge(alpha=self.params["alpha"])

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.feature_names = list(X_train.columns)
        self.init_model()
        self.model.fit(X_train.values, y_train.values)
        self.is_trained = True

    def predict(self, X):
        pred = self.model.predict(X.values)
        return pd.Series(pred, index=X.index, name="pred")

    def get_coefficients(self) -> pd.Series:
        """获取回归系数"""
        return pd.Series(self.model.coef_, index=self.feature_names, name="coef")


class LassoModel(AlphaModel):
    """Lasso 回归模型

    L1 正则化线性回归：min ||y - Xβ||² + α||β||₁
    自动实现稀疏特征选择（部分系数被压缩为零）。

    Parameters
    ----------
    alpha : float
        正则化强度
    max_iter : int
        最大迭代次数
    """

    def __init__(self, alpha: float = 0.001, max_iter: int = 5000, **kwargs):
        super().__init__(name="lasso", params={"alpha": alpha, "max_iter": max_iter, **kwargs})

    def init_model(self):
        from sklearn.linear_model import Lasso
        self.model = Lasso(
            alpha=self.params["alpha"],
            max_iter=self.params["max_iter"],
        )

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.feature_names = list(X_train.columns)
        self.init_model()
        self.model.fit(X_train.values, y_train.values)
        self.is_trained = True

    def predict(self, X):
        pred = self.model.predict(X.values)
        return pd.Series(pred, index=X.index, name="pred")

    def get_coefficients(self) -> pd.Series:
        """获取回归系数"""
        return pd.Series(self.model.coef_, index=self.feature_names, name="coef")

    def selected_features(self) -> list:
        """获取 Lasso 选中的非零特征"""
        coefs = self.get_coefficients()
        return coefs[coefs.abs() > 1e-10].index.tolist()


class ElasticNetModel(AlphaModel):
    """ElasticNet 回归模型

    L1+L2 混合正则化：min ||y - Xβ||² + α(ρ||β||₁ + (1-ρ)||β||₂²/2)

    Parameters
    ----------
    alpha : float
        正则化总强度
    l1_ratio : float
        L1 比例 (0~1)，0=纯Ridge, 1=纯Lasso
    """

    def __init__(self, alpha: float = 0.001, l1_ratio: float = 0.5, **kwargs):
        super().__init__(name="elasticnet",
                         params={"alpha": alpha, "l1_ratio": l1_ratio, **kwargs})

    def init_model(self):
        from sklearn.linear_model import ElasticNet
        self.model = ElasticNet(
            alpha=self.params["alpha"],
            l1_ratio=self.params["l1_ratio"],
            max_iter=5000,
        )

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.feature_names = list(X_train.columns)
        self.init_model()
        self.model.fit(X_train.values, y_train.values)
        self.is_trained = True

    def predict(self, X):
        pred = self.model.predict(X.values)
        return pd.Series(pred, index=X.index, name="pred")
