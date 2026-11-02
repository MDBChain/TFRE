"""WNPS-LSTM-Informer：onestep no321 核心算法。

核心：NeuralProphet-style 历史特征、RFS 排序、LSTM/Informer 与 KNN stacking。
两个基模型接收筛选后的 [B,24,C]，各输出 [B,1,1]。
KNNStacking 接收两个基模型的 NumPy 预测，fit 后 predict 输出 [B,1,1]。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


def build_neuralprophet_style_features(timestamps: pd.Series, y_raw: np.ndarray):

    ts = pd.to_datetime(timestamps)
    y = pd.Series(y_raw.reshape(-1).astype(np.float32))

    yhat1 = y.shift(1).rolling(window=24, min_periods=1).mean()
    yhat1 = yhat1.bfill().ffill()

    trend = y.rolling(window=24, min_periods=1).mean()
    trend = trend.bfill().ffill()

    doy = ts.dt.dayofyear.values.astype(np.float32)
    weekday = ts.dt.weekday.values.astype(np.float32)
    hour = ts.dt.hour.values.astype(np.float32)

    seasonal_yearly = np.sin(2 * np.pi * doy / 365.0)
    seasonal_weekly = np.sin(2 * np.pi * weekday / 7.0)
    seasonal_daily = np.sin(2 * np.pi * hour / 24.0)

    feats = np.stack(
        [
            yhat1.values,
            trend.values,
            seasonal_yearly,
            seasonal_weekly,
            seasonal_daily,
        ],
        axis=1,
    ).astype(np.float32)

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats


class RankedFeatureSelector:

    def __init__(self, top_k=8, force_indices=None, random_state=0):
        self.top_k = top_k
        self.force_indices = [] if force_indices is None else list(force_indices)
        self.random_state = random_state
        self.selected_indices_ = None
        self.rank_table_ = None

    @staticmethod
    def _summary_features(X):
        # X: [N, L, C]
        mean_feat = X.mean(axis=1)
        last_feat = X[:, -1, :]
        std_feat = X.std(axis=1)
        return np.concatenate([mean_feat, last_feat, std_feat], axis=1)

    @staticmethod
    def _aggregate_scores(scores, c):
        scores = np.asarray(scores).reshape(-1)
        if len(scores) != 3 * c:
            return np.zeros(c, dtype=np.float32)
        scores = np.abs(scores).reshape(3, c)
        return scores.sum(axis=0).astype(np.float32)

    @staticmethod
    def _rank_from_scores(scores):
        scores = np.nan_to_num(np.asarray(scores, dtype=np.float32), nan=0.0)
        order = np.argsort(-scores)
        ranks = np.empty_like(order, dtype=np.float32)
        ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float32)
        return ranks

    def fit(self, X, y):
        # X: [N,L,C], y: [N,1,1]
        n, _, c = X.shape
        y_vec = y.reshape(n, -1)[:, 0]
        X_sum = self._summary_features(X)

        score_list = []

        # 1) Variance Threshold ranking: 通道方差越大，排序越靠前
        try:
            vt_score = X.reshape(-1, c).var(axis=0)
            score_list.append(vt_score)
        except Exception:
            score_list.append(np.ones(c, dtype=np.float32))

        # 对聚合统计量做标准化，供后续监督式特征选择使用
        try:
            X_std = StandardScaler().fit_transform(X_sum)
        except Exception:
            X_std = X_sum

        # 2) Lasso ranking
        try:
            lasso = Lasso(alpha=1e-4, max_iter=10000, random_state=self.random_state)
            lasso.fit(X_std, y_vec)
            lasso_score = self._aggregate_scores(lasso.coef_, c)
            if np.allclose(lasso_score, 0):
                lasso_score = np.ones(c, dtype=np.float32)
            score_list.append(lasso_score)
        except Exception:
            score_list.append(np.ones(c, dtype=np.float32))

        # 3) Random Forest ranking
        try:
            rf = RandomForestRegressor(
                n_estimators=80,
                max_depth=8,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1,
            )
            rf.fit(X_sum, y_vec)
            rf_score = self._aggregate_scores(rf.feature_importances_, c)
            score_list.append(rf_score)
        except Exception:
            score_list.append(np.ones(c, dtype=np.float32))

        # 4) RFE ranking
        try:
            n_select_summary = max(1, min(self.top_k * 3, X_sum.shape[1] // 2 if X_sum.shape[1] > 1 else 1))
            rfe_est = RandomForestRegressor(
                n_estimators=40,
                max_depth=6,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1,
            )
            rfe = RFE(estimator=rfe_est, n_features_to_select=n_select_summary, step=0.25)
            rfe.fit(X_sum, y_vec)
            rfe_score = self._aggregate_scores(1.0 / rfe.ranking_.astype(np.float32), c)
            score_list.append(rfe_score)
        except Exception:
            score_list.append(np.ones(c, dtype=np.float32))

        rank_mat = np.stack([self._rank_from_scores(s) for s in score_list], axis=0)
        rank_sum = rank_mat.sum(axis=0)

        selected = []
        for idx in self.force_indices:
            if 0 <= idx < c and idx not in selected:
                selected.append(idx)

        for idx in np.argsort(rank_sum):
            idx = int(idx)
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= min(self.top_k, c):
                break

        self.selected_indices_ = np.array(selected, dtype=np.int64)
        self.rank_table_ = rank_sum
        return self

    def transform(self, X):
        if self.selected_indices_ is None:
            raise RuntimeError("RankedFeatureSelector must be fitted before transform.")
        return X[:, :, self.selected_indices_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


class LSTMBaseModel(nn.Module):
    def __init__(self, c_in, hidden_dim=128, num_layers=2, pred_len=1, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.lstm = nn.LSTM(
            input_size=c_in,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pred_len),
        )

    def forward(self, x):
        # x: [B,L,C]
        out, _ = self.lstm(x)
        h_last = out[:, -1, :]
        pred = self.head(h_last).view(-1, self.pred_len, 1)
        return pred


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class InformerEncoderLayer(nn.Module):

    def __init__(self, d_model=128, n_heads=4, d_ff=256, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class InformerBaseModel(nn.Module):
    def __init__(
        self,
        c_in,
        d_model=128,
        n_heads=4,
        e_layers=2,
        d_ff=256,
        pred_len=1,
        dropout=0.1,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.input_proj = nn.Linear(c_in, d_model)
        self.pos = PositionalEncoding(d_model=d_model, max_len=512)
        self.layers = nn.ModuleList([
            InformerEncoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(e_layers)
        ])
        # self-attention distilling: Conv1d + ELU + MaxPool
        self.distills = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
                nn.ELU(),
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            )
            for _ in range(max(0, e_layers - 1))
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, pred_len),
        )

    def forward(self, x):
        # x: [B,L,C]
        h = self.input_proj(x)
        h = self.pos(h)

        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.distills) and h.size(1) > 2:
                h = self.distills[i](h.transpose(1, 2)).transpose(1, 2)

        pooled = h.mean(dim=1)
        pred = self.head(pooled).view(-1, self.pred_len, 1)
        return pred


class KNNStacking:
    """两个基模型预测的 KNN 融合；基模型参数由外部训练流程提供。"""

    def __init__(self, n_neighbors=8):
        self.n_neighbors = n_neighbors
        self.model = None

    @staticmethod
    def meta_features(lstm_predictions, informer_predictions):
        """预测为 NumPy 数组，单步形状 [N,1,1]；输出 [N,2]。"""
        a = np.asarray(lstm_predictions)
        b = np.asarray(informer_predictions)
        if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (1, 1):
            raise ValueError("两个基模型预测必须具有相同的 [N,1,1] 形状")
        return np.concatenate([a.reshape(len(a), -1), b.reshape(len(b), -1)], axis=1)

    def fit(self, lstm_predictions, informer_predictions, targets):
        meta = self.meta_features(lstm_predictions, informer_predictions)
        if len(meta) == 0:
            raise ValueError("KNN 融合样本不能为空")
        self.model = KNeighborsRegressor(
            n_neighbors=max(1, min(self.n_neighbors, len(meta))),
            weights="uniform",
            metric="manhattan",
        )
        self.model.fit(meta, np.asarray(targets).reshape(len(meta), -1))
        return self

    def predict(self, lstm_predictions, informer_predictions):
        if self.model is None:
            raise RuntimeError("请先调用 fit 拟合 KNN 融合器")
        meta = self.meta_features(lstm_predictions, informer_predictions)
        return self.model.predict(meta).reshape(-1, 1, 1)
