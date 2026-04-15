"""交易成本模型

手续费、滑点、冲击成本建模。
"""

import numpy as np


class CostModel:
    """交易成本模型

    Parameters
    ----------
    commission_rate : float
        手续费率（双边），如 0.0003 表示万三
    slippage_rate : float
        滑点率（单边），如 0.0001 表示万一
    impact_coeff : float
        冲击成本系数
    """

    def __init__(
        self,
        commission_rate: float = 0.0003,
        slippage_rate: float = 0.0001,
        impact_coeff: float = 0.0,
    ):
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.impact_coeff = impact_coeff

    def calc_cost(self, turnover: float) -> float:
        """计算单期交易成本

        Parameters
        ----------
        turnover : float
            单边换手率

        Returns
        -------
        float
            总交易成本（占组合价值比例）
        """
        commission = turnover * self.commission_rate * 2  # 双边
        slippage = turnover * self.slippage_rate * 2
        impact = self.impact_coeff * np.sqrt(turnover) if self.impact_coeff > 0 else 0
        return commission + slippage + impact

    def __repr__(self):
        return (
            f"CostModel(commission={self.commission_rate:.4f}, "
            f"slippage={self.slippage_rate:.4f}, "
            f"impact={self.impact_coeff:.4f})"
        )
