"""树模型

LightGBM / XGBoost 梯度提升树模型实现。
"""

import numpy as np
import pandas as pd
from .base import AlphaModel


class LightGBMModel(AlphaModel):
    """LightGBM 模型

    Parameters
    ----------
    task : str
        'regression' 或 'ranking'
    n_estimators : int
        树的数量
    max_depth : int
        最大深度
    learning_rate : float
        学习率
    num_leaves : int
        叶子数量
    subsample : float
        行采样比例
    colsample_bytree : float
        列采样比例
    early_stopping_rounds : int
        早停轮数
    """

    def __init__(self, task: str = "regression", n_estimators: int = 200,
                 max_depth: int = 6, learning_rate: float = 0.05,
                 num_leaves: int = 31, subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 early_stopping_rounds: int = 30, **kwargs):
        params = {
            "task": task,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "early_stopping_rounds": early_stopping_rounds,
            **kwargs,
        }
        super().__init__(name="lightgbm", params=params)

    def init_model(self):
        import lightgbm as lgb

        lgb_params = {
            "n_estimators": self.params["n_estimators"],
            "max_depth": self.params["max_depth"],
            "learning_rate": self.params["learning_rate"],
            "num_leaves": self.params["num_leaves"],
            "subsample": self.params["subsample"],
            "colsample_bytree": self.params["colsample_bytree"],
            "verbosity": -1,
            "n_jobs": -1,
        }

        if self.params["task"] == "regression":
            self.model = lgb.LGBMRegressor(**lgb_params)
        else:
            self.model = lgb.LGBMClassifier(**lgb_params)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        import lightgbm as lgb

        self.feature_names = list(X_train.columns)
        self.init_model()

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val.values, y_val.values)]
            fit_params["callbacks"] = [
                lgb.early_stopping(self.params["early_stopping_rounds"], verbose=False),
                lgb.log_evaluation(period=0),
            ]

        self.model.fit(X_train.values, y_train.values, **fit_params)
        self.is_trained = True

    def predict(self, X):
        pred = self.model.predict(X.values)
        return pd.Series(pred, index=X.index, name="pred")

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """获取特征重要性

        Parameters
        ----------
        importance_type : str
            'gain' 或 'split'
        """
        imp = self.model.booster_.feature_importance(importance_type=importance_type)
        return pd.Series(imp, index=self.feature_names, name="importance").sort_values(ascending=False)


class XGBoostModel(AlphaModel):
    """XGBoost 模型

    Parameters
    ----------
    task : str
        'regression' 或 'classification'
    n_estimators : int
        树的数量
    max_depth : int
        最大深度
    learning_rate : float
        学习率
    subsample : float
        行采样比例
    colsample_bytree : float
        列采样比例
    early_stopping_rounds : int
        早停轮数
    """

    def __init__(self, task: str = "regression", n_estimators: int = 200,
                 max_depth: int = 6, learning_rate: float = 0.05,
                 subsample: float = 0.8, colsample_bytree: float = 0.8,
                 early_stopping_rounds: int = 30, **kwargs):
        params = {
            "task": task,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "early_stopping_rounds": early_stopping_rounds,
            **kwargs,
        }
        super().__init__(name="xgboost", params=params)

    def init_model(self):
        import xgboost as xgb

        xgb_params = {
            "n_estimators": self.params["n_estimators"],
            "max_depth": self.params["max_depth"],
            "learning_rate": self.params["learning_rate"],
            "subsample": self.params["subsample"],
            "colsample_bytree": self.params["colsample_bytree"],
            "verbosity": 0,
            "n_jobs": -1,
        }

        if self.params["task"] == "regression":
            self.model = xgb.XGBRegressor(**xgb_params)
        else:
            self.model = xgb.XGBClassifier(**xgb_params)

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.feature_names = list(X_train.columns)
        self.init_model()

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val.values, y_val.values)]
            fit_params["verbose"] = False

        self.model.fit(X_train.values, y_train.values, **fit_params)
        self.is_trained = True

    def predict(self, X):
        pred = self.model.predict(X.values)
        return pd.Series(pred, index=X.index, name="pred")

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """获取特征重要性"""
        imp = self.model.get_booster().get_score(importance_type=importance_type)
        # XGBoost 返回字典 {f0: value, f1: value, ...}
        result = {}
        for i, name in enumerate(self.feature_names):
            key = f"f{i}"
            result[name] = imp.get(key, 0)
        return pd.Series(result, name="importance").sort_values(ascending=False)
