"""DLinear：onestep no321 核心算法。

核心：移动平均分解与季节/趋势线性预测。DLinearST1 接收 [B,24,C]，输出 [B,1,1]。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """
    Moving average block used in DLinear.
    Input/Output: [B, L, C]
    """
    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: [B, L, C]
        if self.kernel_size <= 1:
            return x
        pad_len = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad_len, 1)
        end = x[:, -1:, :].repeat(1, pad_len, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class SeriesDecomp(nn.Module):
    """
    x = seasonal + trend
    """
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class DLinearST1(nn.Module):
    """
    DLinear for 1h single-step forecasting.
    输入：历史天气 + 历史出力 + 历史时间
    输出：未来1步 POWER
    不使用未来特征。
    """
    def __init__(
        self,
        c_in,
        target_idx,
        seq_len=24,
        pred_len=1,
        kernel_size=25,
        individual=False,
    ):
        super().__init__()
        self.c_in = c_in
        self.target_idx = target_idx
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.individual = individual

        self.decompsition = SeriesDecomp(kernel_size)

        if individual:
            self.linear_seasonal = nn.ModuleList()
            self.linear_trend = nn.ModuleList()
            for _ in range(c_in):
                self.linear_seasonal.append(nn.Linear(seq_len, pred_len))
                self.linear_trend.append(nn.Linear(seq_len, pred_len))
        else:
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        """
        x: [B, HIST_LEN, C_in]
        return: [B, 1, 1]
        """
        seasonal_init, trend_init = self.decompsition(x)
        seasonal_init = seasonal_init.permute(0, 2, 1)  # [B, C, L]
        trend_init = trend_init.permute(0, 2, 1)        # [B, C, L]

        if self.individual:
            seasonal_output = torch.zeros(
                x.size(0), self.c_in, self.pred_len,
                dtype=x.dtype, device=x.device
            )
            trend_output = torch.zeros_like(seasonal_output)
            for i in range(self.c_in):
                seasonal_output[:, i, :] = self.linear_seasonal[i](seasonal_init[:, i, :])
                trend_output[:, i, :] = self.linear_trend[i](trend_init[:, i, :])
        else:
            seasonal_output = self.linear_seasonal(seasonal_init)
            trend_output = self.linear_trend(trend_init)

        out = seasonal_output + trend_output            # [B, C, pred_len]
        target_out = out[:, self.target_idx, :]         # [B, pred_len]
        return target_out.unsqueeze(-1)
