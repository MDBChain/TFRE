"""MC-PVPN：onestep no321 核心算法。

核心：历史天气 model-chain proxy、PV 后处理网络与 Monte Carlo CRPS。
输入 [B,24,C_weather+1+C_time]，输出 mu、sigma，均为 [B,1,1]。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

Y_LOWER = 0.0
Y_UPPER = 1.0
SIGMA_EPS = 1e-4


def crps_normal_mc(mu, sigma, y, n_samples=32):
    """
    Monte Carlo CRPS:
        CRPS(F, y) = E|X-y| - 0.5 E|X-X'|

    mu/sigma/y: [B, P, 1]

    GEFCom Solar 的 POWER 在常用版本中通常为归一化功率，
    原始指标也使用 1 - RMSE / 1 - MAE，因此这里将采样裁剪到 [0,1]，
    对应 PV 输出物理范围约束。
    """
    sigma = torch.clamp(sigma, min=SIGMA_EPS)

    eps1 = torch.randn((n_samples,) + mu.shape, device=mu.device, dtype=mu.dtype)
    eps2 = torch.randn((n_samples,) + mu.shape, device=mu.device, dtype=mu.dtype)

    x1 = mu.unsqueeze(0) + sigma.unsqueeze(0) * eps1
    x2 = mu.unsqueeze(0) + sigma.unsqueeze(0) * eps2

    x1 = torch.clamp(x1, Y_LOWER, Y_UPPER)
    x2 = torch.clamp(x2, Y_LOWER, Y_UPPER)

    term1 = torch.mean(torch.abs(x1 - y.unsqueeze(0)))
    term2 = 0.5 * torch.mean(torch.abs(x1 - x2))
    return term1 - term2


class ModelChainPVppNN_ST1_NoFuture(nn.Module):
    """
    用于 GEFCom 1h 单步预测的无未来特征版本。

    历史输入:
        x_hist: [B, 24, C_hist]
        C_hist = 历史天气变量 + 历史 POWER + 历史时间特征

    方法:
        1) 从历史天气构造 historical raw model-chain proxy；
        2) 聚合历史 raw proxy、历史功率、历史天气、历史时间统计量；
        3) PV post-processing NN 得到历史隐藏表示 h；
        4) 输出 mu/sigma，并用 CRPS 训练。
    """
    def __init__(
        self,
        c_weather,
        c_time,
        target_idx,
        hist_len=24,
        pred_len=1,
        d_model=256,
        dropout=0.15,
    ):
        super().__init__()
        self.c_weather = c_weather
        self.c_time = c_time
        self.target_idx = target_idx
        self.hist_len = hist_len
        self.pred_len = pred_len
        self.d_model = d_model

        # 历史 PVpp 特征维度：
        # raw proxy: last, mean, std, min, max, q10, q50, q90 = 8
        # y_hist: last, mean, std, min, max = 5
        # weather: last, mean, std, min, max = 5 * Cw
        # time: last, mean, std = 3 * Ct
        raw_dim = 8 + 5 + 5 * c_weather + 3 * c_time
        self.raw_dim = raw_dim

        self.hist_backbone = nn.Sequential(
            nn.Linear(raw_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
        )

        # 单步预测时，将历史后处理表示转为 [B, 1, D]
        self.hist_to_seq = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, pred_len * d_model),
        )

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.mu_head = nn.Linear(d_model, 1)
        self.sigma_head = nn.Linear(d_model, 1)

    @staticmethod
    def _seq_quantile(x, q):
        """
        x: [B, L, 1]
        return: [B, 1, 1]
        """
        if x.shape[1] == 1:
            return x
        xs, _ = torch.sort(x, dim=1)
        idx = int(round((x.shape[1] - 1) * q))
        idx = max(0, min(idx, x.shape[1] - 1))
        return xs[:, idx:idx + 1, :]

    def _build_raw_proxy_sequence(self, x_weather):
        """
        x_weather: [B, L, Cw]

        使用历史天气构造 raw model-chain proxy。
        当前 GEFCom 输入没有 ECMWF ensemble 和电站物理参数，
        因此用天气变量统计构造可运行的 raw PV proxy。
        """
        w_mean = x_weather.mean(dim=-1, keepdim=True)
        w_max = x_weather.max(dim=-1, keepdim=True).values
        w_std = x_weather.std(dim=-1, keepdim=True)

        raw_seq = 0.60 * w_mean + 0.30 * w_max + 0.10 * w_std
        raw_seq = torch.clamp(raw_seq, 0.0, 1.0)
        return raw_seq

    def _build_hist_pp_features(self, x_hist):
        """
        x_hist: [B, L, Cw + 1 + Ct]
        return: [B, 1, raw_dim]
        """
        x_weather = x_hist[:, :, :self.c_weather]
        y_hist = x_hist[:, :, self.target_idx:self.target_idx + 1]
        t_hist = x_hist[:, :, self.target_idx + 1:]

        raw_seq = self._build_raw_proxy_sequence(x_weather)

        raw_last = raw_seq[:, -1:, :]
        raw_mean = raw_seq.mean(dim=1, keepdim=True)
        raw_std = raw_seq.std(dim=1, keepdim=True)
        raw_min = raw_seq.min(dim=1, keepdim=True).values
        raw_max = raw_seq.max(dim=1, keepdim=True).values
        raw_q10 = self._seq_quantile(raw_seq, 0.10)
        raw_q50 = self._seq_quantile(raw_seq, 0.50)
        raw_q90 = self._seq_quantile(raw_seq, 0.90)

        y_last = y_hist[:, -1:, :]
        y_mean = y_hist.mean(dim=1, keepdim=True)
        y_std = y_hist.std(dim=1, keepdim=True)
        y_min = y_hist.min(dim=1, keepdim=True).values
        y_max = y_hist.max(dim=1, keepdim=True).values

        x_last = x_weather[:, -1:, :]
        x_mean = x_weather.mean(dim=1, keepdim=True)
        x_std = x_weather.std(dim=1, keepdim=True)
        x_min = x_weather.min(dim=1, keepdim=True).values
        x_max = x_weather.max(dim=1, keepdim=True).values

        t_last = t_hist[:, -1:, :]
        t_mean = t_hist.mean(dim=1, keepdim=True)
        t_std = t_hist.std(dim=1, keepdim=True)

        pp_feat = torch.cat(
            [
                raw_last,
                raw_mean,
                raw_std,
                raw_min,
                raw_max,
                raw_q10,
                raw_q50,
                raw_q90,
                y_last,
                y_mean,
                y_std,
                y_min,
                y_max,
                x_last,
                x_mean,
                x_std,
                x_min,
                x_max,
                t_last,
                t_mean,
                t_std,
            ],
            dim=-1,
        )
        return pp_feat

    def forward(self, x_hist):
        """
        x_hist: [B, 24, Cw + 1 + Ct]
        return:
            mu:    [B, 1, 1]
            sigma: [B, 1, 1]
        """
        hist_feat = self._build_hist_pp_features(x_hist)        # [B,1,raw_dim]
        h0 = self.hist_backbone(hist_feat).squeeze(1)           # [B,D]

        h = self.hist_to_seq(h0).view(-1, self.pred_len, self.d_model)  # [B,1,D]
        h = self.norm(h)
        h = self.dropout(h)

        mu = torch.sigmoid(self.mu_head(h))
        sigma = F.softplus(self.sigma_head(h)) + SIGMA_EPS
        return mu, sigma
