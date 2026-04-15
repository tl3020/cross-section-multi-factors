"""神经网络模型

MLP / LSTM 基于 PyTorch 的实现。
"""

import numpy as np
import pandas as pd
from .base import AlphaModel


class MLPModel(AlphaModel):
    """多层感知器 (MLP)

    Parameters
    ----------
    hidden_dims : list[int]
        隐藏层维度列表
    dropout : float
        Dropout 比例
    lr : float
        学习率
    epochs : int
        训练轮数
    batch_size : int
        批大小
    early_stop_patience : int
        早停耐心值
    """

    def __init__(self, hidden_dims: list = None, dropout: float = 0.3,
                 lr: float = 1e-3, epochs: int = 50, batch_size: int = 256,
                 early_stop_patience: int = 10, **kwargs):
        params = {
            "hidden_dims": hidden_dims or [64, 32],
            "dropout": dropout,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "early_stop_patience": early_stop_patience,
            **kwargs,
        }
        super().__init__(name="mlp", params=params)

    def init_model(self):
        import torch
        import torch.nn as nn

        class MLP(nn.Module):
            def __init__(self, input_dim, hidden_dims, dropout):
                super().__init__()
                layers = []
                prev_dim = input_dim
                for h_dim in hidden_dims:
                    layers.extend([
                        nn.Linear(prev_dim, h_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                    ])
                    prev_dim = h_dim
                layers.append(nn.Linear(prev_dim, 1))
                self.net = nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x).squeeze(-1)

        self._mlp_cls = MLP

    def train(self, X_train, y_train, X_val=None, y_val=None):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        self.feature_names = list(X_train.columns)
        self.init_model()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_dim = X_train.shape[1]
        model = self._mlp_cls(input_dim, self.params["hidden_dims"], self.params["dropout"]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.params["lr"])
        criterion = nn.MSELoss()

        # 数据准备
        X_t = torch.FloatTensor(X_train.values).to(device)
        y_t = torch.FloatTensor(y_train.values).to(device)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.params["batch_size"], shuffle=True)

        if X_val is not None:
            X_v = torch.FloatTensor(X_val.values).to(device)
            y_v = torch.FloatTensor(y_val.values).to(device)

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.params["epochs"]):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()

            # 验证集早停
            if X_val is not None:
                model.eval()
                with torch.no_grad():
                    val_pred = model(X_v)
                    val_loss = criterion(val_pred, y_v).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self.params["early_stop_patience"]:
                        model.load_state_dict(best_state)
                        break

        self.model = model.cpu()
        self.device = device
        self.is_trained = True

    def predict(self, X):
        import torch
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X.values)
            pred = self.model(X_t).numpy()
        return pd.Series(pred, index=X.index, name="pred")


class LSTMModel(AlphaModel):
    """LSTM 序列模型

    Parameters
    ----------
    hidden_size : int
        LSTM 隐藏层大小
    num_layers : int
        LSTM 层数
    seq_len : int
        输入序列长度（回看天数）
    dropout : float
        Dropout 比例
    lr : float
        学习率
    epochs : int
        训练轮数
    batch_size : int
        批大小
    """

    def __init__(self, hidden_size: int = 64, num_layers: int = 2,
                 seq_len: int = 20, dropout: float = 0.2,
                 lr: float = 1e-3, epochs: int = 30, batch_size: int = 128,
                 **kwargs):
        params = {
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "seq_len": seq_len,
            "dropout": dropout,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            **kwargs,
        }
        super().__init__(name="lstm", params=params)

    def init_model(self):
        import torch
        import torch.nn as nn

        class LSTMNet(nn.Module):
            def __init__(self, input_size, hidden_size, num_layers, dropout):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0,
                )
                self.fc = nn.Linear(hidden_size, 1)

            def forward(self, x):
                # x: (batch, seq_len, features)
                out, _ = self.lstm(x)
                # 取最后一个时步的输出
                out = self.fc(out[:, -1, :])
                return out.squeeze(-1)

        self._lstm_cls = LSTMNet

    def _build_sequences(self, X: pd.DataFrame, y: pd.Series = None):
        """将 Panel Data 转为 3D 序列 (samples, seq_len, features)"""
        seq_len = self.params["seq_len"]
        symbols = X.index.get_level_values("symbol").unique()
        dates = X.index.get_level_values("date").unique().sort_values()

        X_pivot = {}
        for col in X.columns:
            X_pivot[col] = X[col].unstack("symbol")

        sequences = []
        targets = []
        indices = []

        for sym in symbols:
            for i in range(seq_len, len(dates)):
                date = dates[i]
                seq_dates = dates[i - seq_len:i]

                seq = []
                valid = True
                for col in X.columns:
                    vals = X_pivot[col].loc[seq_dates, sym].values
                    if np.any(np.isnan(vals)):
                        valid = False
                        break
                    seq.append(vals)

                if not valid:
                    continue

                sequences.append(np.array(seq).T)  # (seq_len, features)
                indices.append((date, sym))

                if y is not None:
                    try:
                        targets.append(y.loc[(date, sym)])
                    except KeyError:
                        sequences.pop()
                        indices.pop()

        if not sequences:
            return np.array([]), np.array([]), []

        X_3d = np.array(sequences)  # (n, seq_len, features)
        y_arr = np.array(targets) if targets else None
        return X_3d, y_arr, indices

    def train(self, X_train, y_train, X_val=None, y_val=None):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        self.feature_names = list(X_train.columns)
        self.init_model()

        X_3d, y_arr, _ = self._build_sequences(X_train, y_train)
        if len(X_3d) == 0:
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_size = X_3d.shape[2]
        model = self._lstm_cls(
            input_size, self.params["hidden_size"],
            self.params["num_layers"], self.params["dropout"]
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.params["lr"])
        criterion = nn.MSELoss()

        X_t = torch.FloatTensor(X_3d).to(device)
        y_t = torch.FloatTensor(y_arr).to(device)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.params["batch_size"], shuffle=True)

        for epoch in range(self.params["epochs"]):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        self.model = model.cpu()
        self.is_trained = True

    def predict(self, X):
        import torch

        X_3d, _, indices = self._build_sequences(X)
        if len(X_3d) == 0:
            return pd.Series(dtype=float, name="pred")

        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X_3d)
            pred = self.model(X_t).numpy()

        idx = pd.MultiIndex.from_tuples(indices, names=["date", "symbol"])
        return pd.Series(pred, index=idx, name="pred")
