"""回测引擎

截面多因子策略的向量化回测框架。
"""

import numpy as np
import pandas as pd
from .cost_model import CostModel
from .metrics import calc_performance_metrics


class CrossSectionBacktest:
    """截面多因子策略向量化回测引擎

    Parameters
    ----------
    cost_model : CostModel, optional
        交易成本模型
    rebalance_freq : str
        调仓频率: 'daily', 'weekly', 'monthly'
    top_n : int or float
        多头/空头组的品种数量。int 为固定数量，float(0-1) 为比例
    weight_method : str
        权重方案: 'equal', 'signal', 'inv_vol'
    long_only : bool
        是否仅做多（不做空）
    """

    def __init__(
        self,
        cost_model: CostModel = None,
        rebalance_freq: str = "daily",
        top_n: int | float = 5,
        weight_method: str = "equal",
        long_only: bool = False,
    ):
        self.cost_model = cost_model or CostModel()
        self.rebalance_freq = rebalance_freq
        self.top_n = top_n
        self.weight_method = weight_method
        self.long_only = long_only

    def run(
        self,
        signal: pd.DataFrame,
        close: pd.DataFrame,
        volatility: pd.DataFrame = None,
    ) -> dict:
        """执行回测

        Parameters
        ----------
        signal : pd.DataFrame
            综合信号/得分，MultiIndex (date, symbol)，单列
        close : pd.DataFrame
            收盘价，MultiIndex (date, symbol)，单列
        volatility : pd.DataFrame, optional
            波动率（用于 inv_vol 加权），MultiIndex (date, symbol)

        Returns
        -------
        dict
            回测结果：
            - daily_return: 日收益率
            - nav: 净值曲线
            - turnover: 换手率序列
            - positions: 持仓矩阵
            - metrics: 绩效指标
        """
        dates = signal.index.get_level_values("date").unique().sort_values()
        rebalance_dates = self._get_rebalance_dates(dates)

        all_returns = []
        all_turnovers = []
        prev_weights = None

        for i, date in enumerate(dates):
            try:
                cross_signal = signal.loc[date].iloc[:, 0] if isinstance(signal.loc[date], pd.DataFrame) else signal.loc[date]
                cross_close = close.loc[date].iloc[:, 0] if isinstance(close.loc[date], pd.DataFrame) else close.loc[date]
            except KeyError:
                continue

            # 计算未来一期收益率
            if i + 1 < len(dates):
                next_date = dates[i + 1]
                try:
                    next_close = close.loc[next_date].iloc[:, 0] if isinstance(close.loc[next_date], pd.DataFrame) else close.loc[next_date]
                except KeyError:
                    continue
            else:
                continue

            # 在调仓日计算新权重
            if date in rebalance_dates:
                target_weights = self._calc_weights(
                    cross_signal, volatility.loc[date] if volatility is not None else None
                )
            elif prev_weights is not None:
                target_weights = prev_weights
            else:
                continue

            # 计算换手率
            if prev_weights is not None:
                # 对齐 index
                aligned = pd.DataFrame({
                    "prev": prev_weights,
                    "curr": target_weights,
                }).fillna(0)
                turnover = (aligned["curr"] - aligned["prev"]).abs().sum() / 2
            else:
                turnover = target_weights.abs().sum() / 2

            # 计算每个品种的收益
            common_symbols = target_weights.index.intersection(cross_close.index).intersection(next_close.index)
            if len(common_symbols) == 0:
                continue

            w = target_weights[common_symbols]
            ret = next_close[common_symbols] / cross_close[common_symbols] - 1

            # 组合收益（扣除交易成本）
            gross_return = (w * ret).sum()
            cost = self.cost_model.calc_cost(turnover)
            net_return = gross_return - cost

            all_returns.append({"date": dates[i + 1], "return": net_return, "gross_return": gross_return})
            all_turnovers.append({"date": date, "turnover": turnover})

            prev_weights = target_weights

        if not all_returns:
            return {"daily_return": pd.Series(), "nav": pd.Series(), "metrics": {}}

        daily_return = pd.DataFrame(all_returns).set_index("date")["return"]
        gross_return = pd.DataFrame(all_returns).set_index("date")["gross_return"]
        nav = (1 + daily_return).cumprod()
        turnover_series = pd.DataFrame(all_turnovers).set_index("date")["turnover"]

        metrics = calc_performance_metrics(daily_return)
        metrics["avg_turnover"] = turnover_series.mean()
        metrics["gross_ann_return"] = gross_return.mean() * 252
        metrics["cost_drag"] = metrics["gross_ann_return"] - metrics.get("ann_return", 0)

        return {
            "daily_return": daily_return,
            "nav": nav,
            "turnover": turnover_series,
            "metrics": metrics,
        }

    def _get_rebalance_dates(self, dates: pd.DatetimeIndex) -> set:
        """根据调仓频率筛选调仓日"""
        if self.rebalance_freq == "daily":
            return set(dates)
        elif self.rebalance_freq == "weekly":
            # 每周一（或该周第一个交易日）
            df = pd.DataFrame({"date": dates})
            df["week"] = df["date"].dt.isocalendar().week
            df["year"] = df["date"].dt.year
            return set(df.groupby(["year", "week"])["date"].first())
        elif self.rebalance_freq == "monthly":
            df = pd.DataFrame({"date": dates})
            df["month"] = df["date"].dt.month
            df["year"] = df["date"].dt.year
            return set(df.groupby(["year", "month"])["date"].first())
        return set(dates)

    def _calc_weights(
        self,
        signal: pd.Series,
        volatility: pd.Series = None,
    ) -> pd.Series:
        """计算目标权重"""
        signal = signal.dropna().sort_values(ascending=False)

        if len(signal) == 0:
            return pd.Series(dtype=float)

        # 确定多头/空头组大小
        if isinstance(self.top_n, float):
            n = max(1, int(len(signal) * self.top_n))
        else:
            n = min(self.top_n, len(signal) // 2)

        long_symbols = signal.head(n).index
        short_symbols = signal.tail(n).index if not self.long_only else pd.Index([])

        if self.weight_method == "equal":
            long_w = pd.Series(1.0 / n, index=long_symbols)
            if not self.long_only:
                short_w = pd.Series(-1.0 / n, index=short_symbols)
                return pd.concat([long_w, short_w])
            return long_w

        elif self.weight_method == "signal":
            long_s = signal[long_symbols].abs()
            long_w = long_s / long_s.sum()
            if not self.long_only:
                short_s = signal[short_symbols].abs()
                short_w = -short_s / short_s.sum()
                return pd.concat([long_w, short_w])
            return long_w

        elif self.weight_method == "inv_vol":
            if volatility is None:
                return self._calc_weights(signal, None)
            vol = volatility.reindex(long_symbols).dropna()
            vol = vol.replace(0, np.nan).dropna()
            if len(vol) == 0:
                return pd.Series(1.0 / n, index=long_symbols)
            inv_vol = 1.0 / vol
            long_w = inv_vol / inv_vol.sum()
            if not self.long_only:
                vol_short = volatility.reindex(short_symbols).dropna().replace(0, np.nan).dropna()
                if len(vol_short) > 0:
                    inv_vol_short = 1.0 / vol_short
                    short_w = -inv_vol_short / inv_vol_short.sum()
                    return pd.concat([long_w, short_w])
            return long_w

        return pd.Series(dtype=float)
