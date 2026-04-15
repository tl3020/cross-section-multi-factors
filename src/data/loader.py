"""数据加载器

从各类数据源加载行情数据并构建主力合约连续数据。
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml


def load_symbols_config(config_path: str = "configs/symbols.yaml") -> dict:
    """加载品种池配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_all_symbols(config_path: str = "configs/symbols.yaml") -> list[str]:
    """获取所有品种代码的扁平列表"""
    config = load_symbols_config(config_path)
    symbols = []
    for sector_symbols in config.values():
        symbols.extend(sector_symbols)
    return symbols


def load_csv_data(
    csv_path: str,
    symbol_col: str = "symbol",
    date_col: str = "date",
    parse_dates: bool = True,
) -> pd.DataFrame:
    """从 CSV 文件加载行情数据

    Parameters
    ----------
    csv_path : str
        CSV 文件路径
    symbol_col : str
        品种代码列名
    date_col : str
        日期列名
    parse_dates : bool
        是否解析日期

    Returns
    -------
    pd.DataFrame
        行情数据，以 (date, symbol) 为 MultiIndex
    """
    df = pd.read_csv(csv_path, parse_dates=[date_col] if parse_dates else False)
    df = df.sort_values([date_col, symbol_col]).reset_index(drop=True)
    df = df.set_index([date_col, symbol_col])
    return df


def load_parquet_data(parquet_path: str) -> pd.DataFrame:
    """从 Parquet 文件加载行情数据"""
    return pd.read_parquet(parquet_path)


def build_continuous_contract(
    df: pd.DataFrame,
    switch_method: str = "volume",
    adjust_method: str = "ratio",
) -> pd.DataFrame:
    """构建主力合约连续数据

    Parameters
    ----------
    df : pd.DataFrame
        原始合约数据，需包含 symbol, contract, date, open, high, low, close, volume, open_interest
    switch_method : str
        切换方法: 'volume'(成交量最大), 'open_interest'(持仓量最大)
    adjust_method : str
        复权方法: 'ratio'(比例复权), 'diff'(差值复权)

    Returns
    -------
    pd.DataFrame
        主力合约连续数据
    """
    if switch_method == "volume":
        switch_col = "volume"
    elif switch_method == "open_interest":
        switch_col = "open_interest"
    else:
        raise ValueError(f"Unknown switch method: {switch_method}")

    result_list = []

    for symbol in df["symbol"].unique():
        sym_data = df[df["symbol"] == symbol].copy()
        dates = sym_data["date"].unique()

        # 每天选成交量/持仓量最大的合约作为主力
        dominant = (
            sym_data.groupby("date")
            .apply(lambda x: x.loc[x[switch_col].idxmax()])
            .reset_index(drop=True)
        )
        dominant = dominant.sort_values("date").reset_index(drop=True)

        # 检测主力合约切换点并复权
        if adjust_method == "ratio" and len(dominant) > 1:
            dominant["adjust_factor"] = 1.0
            for i in range(1, len(dominant)):
                if dominant.iloc[i]["contract"] != dominant.iloc[i - 1]["contract"]:
                    # 切换日：用前一天主力合约和新合约的收盘价比计算复权因子
                    ratio = dominant.iloc[i]["close"] / dominant.iloc[i - 1]["close"]
                    dominant.loc[dominant.index[i:], "adjust_factor"] *= ratio

            # 应用复权因子
            for col in ["open", "high", "low", "close"]:
                dominant[col] = dominant[col] / dominant["adjust_factor"]

        result_list.append(dominant)

    if not result_list:
        return pd.DataFrame()

    return pd.concat(result_list, ignore_index=True)


def create_panel_data(
    df: pd.DataFrame,
    date_col: str = "date",
    symbol_col: str = "symbol",
) -> pd.DataFrame:
    """将普通 DataFrame 转换为 Panel Data 格式（MultiIndex: date × symbol）

    Parameters
    ----------
    df : pd.DataFrame
        包含日期和品种列的 DataFrame
    date_col : str
        日期列名
    symbol_col : str
        品种列名

    Returns
    -------
    pd.DataFrame
        MultiIndex (date, symbol) 的 Panel Data
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([date_col, symbol_col])
    df = df.set_index([date_col, symbol_col])
    return df


def load_crypto_data(
    data_dir: str = r"D:\quant_trading_workspace\crypto_data\binance_perp_1d_kline_20200901_20260414",
    symbols: Optional[list[str]] = None,
    min_history_days: int = 500,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[list[str]] = None,
    use_float32: bool = True,
) -> pd.DataFrame:
    """加载 Binance 永续合约日线 Parquet 数据，构建 Panel Data

    按需加载列、逐文件过滤日期，控制内存占用。

    Parameters
    ----------
    data_dir : str
        parquet 文件所在目录
    symbols : list[str], optional
        指定品种列表（不含 .parquet 后缀），如 ['BTCUSDT', 'ETHUSDT']。
        默认 None 则自动选取 min_history_days 以上的品种。
    min_history_days : int
        自动筛选时的最小历史天数
    start_date : str, optional
        起始日期，如 '2021-01-01'
    end_date : str, optional
        结束日期，如 '2025-12-31'
    columns : list[str], optional
        需要的输出列名子集，如 ['close'] 或 ['close', 'volume', 'turnover']。
        默认 None 则加载全部标准列 (open/high/low/close/volume/turnover/open_interest)。
    use_float32 : bool
        是否将浮点列降为 float32 以节省内存，默认 True

    Returns
    -------
    pd.DataFrame
        MultiIndex (date, symbol) 的 Panel Data
        注: crypto 无真实持仓量，此处用 trades(成交笔数) 近似 open_interest
    """
    # 输出列 → parquet 原始列名的映射
    _col_map = {
        "open": "open", "high": "high", "low": "low", "close": "close",
        "volume": "volume", "turnover": "quote_volume", "open_interest": "trades",
    }
    _all_output_cols = list(_col_map.keys())

    # 确定需要的输出列
    if columns is not None:
        out_cols = [c for c in columns if c in _col_map]
    else:
        out_cols = _all_output_cols

    # 计算需要从 parquet 读取的原始列（只读需要的 + datetime）
    raw_read_cols = ["datetime"] + [_col_map[c] for c in out_cols]

    data_path = Path(data_dir)
    parquet_files = sorted(data_path.glob("*.parquet"))
    parquet_files = [f for f in parquet_files if not f.stem.startswith("_")]

    ts_start = pd.Timestamp(start_date) if start_date else None
    ts_end = pd.Timestamp(end_date) if end_date else None

    all_dfs = []
    for fp in parquet_files:
        sym = fp.stem
        if symbols is not None and sym not in symbols:
            continue

        # 只读取需要的列
        try:
            df = pd.read_parquet(fp, columns=raw_read_cols)
        except (KeyError, ValueError):
            # 文件列名不匹配时回退到全量读取再筛选
            df = pd.read_parquet(fp)
            available = [c for c in raw_read_cols if c in df.columns]
            if "datetime" not in available:
                continue
            df = df[available]

        if "datetime" not in df.columns:
            continue

        # 自动筛选时检查历史长度（用行数近似，避免解析日期）
        if symbols is None and len(df) < min_history_days:
            continue

        df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()

        # 去除同一日期的重复行（保留最后一条）
        df = df.drop_duplicates(subset=["datetime"], keep="last")

        # 逐文件过滤日期范围（在 concat 之前减少内存）
        if ts_start is not None:
            df = df[df["datetime"] >= ts_start]
        if ts_end is not None:
            df = df[df["datetime"] <= ts_end]

        if df.empty:
            continue

        # 重命名
        rename_map = {"datetime": "date"}
        if "quote_volume" in df.columns:
            rename_map["quote_volume"] = "turnover"
        if "trades" in df.columns:
            rename_map["trades"] = "open_interest"
        df = df.rename(columns=rename_map)

        df["symbol"] = sym

        # float64 → float32 节省内存
        if use_float32:
            float_cols = df.select_dtypes("float64").columns
            df[float_cols] = df[float_cols].astype(np.float32)

        all_dfs.append(df)

    if not all_dfs:
        raise FileNotFoundError(f"No valid parquet files found in {data_dir}")

    # 分批 concat 降低峰值内存
    batch_size = 100
    merged = []
    for i in range(0, len(all_dfs), batch_size):
        merged.append(pd.concat(all_dfs[i:i + batch_size], ignore_index=True))
    del all_dfs

    panel = pd.concat(merged, ignore_index=True)
    del merged

    final_cols = ["date", "symbol"] + [c for c in out_cols if c in panel.columns]
    panel = panel[final_cols]
    panel = panel.sort_values(["date", "symbol"]).set_index(["date", "symbol"])
    return panel


def generate_sample_data(
    symbols: Optional[list[str]] = None,
    start_date: str = "2018-01-01",
    end_date: str = "2024-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """生成模拟行情数据用于学习和测试

    生成带有真实统计特征的模拟数据：
    - 波动率聚集效应
    - 品种间适度相关
    - 合理的价格范围

    Parameters
    ----------
    symbols : list[str], optional
        品种列表，默认使用 20 个常见品种
    start_date : str
        起始日期
    end_date : str
        结束日期
    seed : int
        随机数种子

    Returns
    -------
    pd.DataFrame
        模拟行情数据，MultiIndex (date, symbol)
        列: open, high, low, close, volume, open_interest, turnover
    """
    rng = np.random.default_rng(seed)

    if symbols is None:
        symbols = [
            "rb", "hc", "i", "j", "jm",  # 黑色
            "cu", "al", "zn", "ni",        # 有色
            "sc", "fu", "MA", "TA",        # 化工
            "m", "y", "p", "OI", "RM",    # 农产品
            "au", "ag",                     # 贵金属
        ]

    dates = pd.bdate_range(start=start_date, end=end_date)
    n_dates = len(dates)
    n_symbols = len(symbols)

    # 基础价格水平（不同品种价格量级不同）
    base_prices = rng.uniform(1000, 10000, size=n_symbols)

    # 年化波动率（品种间有差异）
    annual_vols = rng.uniform(0.15, 0.40, size=n_symbols)
    daily_vols = annual_vols / np.sqrt(252)

    # 生成相关收益率矩阵
    # 先生成随机相关矩阵
    raw = rng.normal(size=(n_symbols, n_symbols))
    corr_matrix = raw @ raw.T
    d = np.sqrt(np.diag(corr_matrix))
    corr_matrix = corr_matrix / d[:, None] / d[None, :]
    # 确保对角线为1
    np.fill_diagonal(corr_matrix, 1.0)

    # Cholesky 分解
    try:
        L = np.linalg.cholesky(corr_matrix)
    except np.linalg.LinAlgError:
        # 如果不正定，加小的对角扰动
        corr_matrix += np.eye(n_symbols) * 0.1
        L = np.linalg.cholesky(corr_matrix)

    # 生成相关的日收益率
    independent_returns = rng.normal(0, 1, size=(n_dates, n_symbols))
    correlated_returns = independent_returns @ L.T

    # 加入波动率聚集效应（简单 GARCH 模拟）
    returns = np.zeros((n_dates, n_symbols))
    cur_vol = daily_vols.copy()
    for t in range(n_dates):
        returns[t] = correlated_returns[t] * cur_vol
        # 简单的波动率更新
        cur_vol = 0.94 * cur_vol + 0.06 * np.abs(returns[t])

    # 从收益率生成价格
    cum_returns = np.cumsum(returns, axis=0)
    prices = base_prices * np.exp(cum_returns)

    all_records = []
    for j, symbol in enumerate(symbols):
        for t in range(n_dates):
            close = prices[t, j]
            # 用 close 生成 open/high/low
            daily_range = close * daily_vols[j] * rng.uniform(0.5, 2.0)
            open_price = close + rng.normal(0, daily_range * 0.3)
            high = max(open_price, close) + abs(rng.normal(0, daily_range * 0.5))
            low = min(open_price, close) - abs(rng.normal(0, daily_range * 0.5))

            # 成交量和持仓量
            base_vol = rng.uniform(50000, 500000)
            volume = int(base_vol * rng.uniform(0.5, 2.0))
            open_interest = int(base_vol * rng.uniform(1.0, 5.0))
            turnover = volume * close

            all_records.append({
                "date": dates[t],
                "symbol": symbol,
                "open": round(open_price, 2),
                "high": round(high, 2),
                "low": round(low, 2),
                "close": round(close, 2),
                "volume": volume,
                "open_interest": open_interest,
                "turnover": round(turnover, 2),
            })

    df = pd.DataFrame(all_records)
    df = df.set_index(["date", "symbol"]).sort_index()
    return df
