"""DSN：onestep no321 核心算法。

核心：CNN、GRU 双分支与 SAM 特征加权。输入 [B,24,C]，输出 [B,1,1]。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SelfAttentionMechanism(nn.Module):
    """
    DSN 中的 SAM：
    对 CNN-GRU 拼接后的融合特征进行自适应加权。
    输入/输出: [B, D]
    """
    def __init__(self, input_dim: int, reduction: int = 4):
        super().__init__()
        hidden_dim = max(32, input_dim // reduction)
        self.score = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        attn_score = self.score(h)
        attn_weight = torch.softmax(attn_score, dim=-1)
        return h * attn_weight * h.size(-1)


class DSN_ST1_NoFuture(nn.Module):
    """
    1h 单步预测，无未来特征。

    主干输入:
    - 历史天气 + 历史出力 + 历史时间

    不使用:
    - 未来天气
    - 未来时间
    - 未来出力占位

    结构:
    - CNN stream: Conv -> Pool -> Conv -> Pool -> Flatten
    - GRU stream: GRU(32) -> GRU(16) -> Flatten
    - Concatenate -> SAM -> Dense -> 下一步 POWER
    """
    def __init__(
        self,
        c_in_hist: int,
        hist_len: int = 24,
        pred_len: int = 1,
        cnn_filter_1: int = 8,
        cnn_filter_2: int = 16,
        cnn_kernel_size: int = 3,
        cnn_pool_size_1: int = 2,
        cnn_pool_size_2: int = 2,
        gru_hidden_1: int = 32,
        gru_hidden_2: int = 16,
        dense_hidden: int = 32,
        sam_reduction: int = 4,
    ):
        super().__init__()
        self.c_in_hist = c_in_hist
        self.hist_len = hist_len
        self.pred_len = pred_len

        if hist_len % cnn_pool_size_1 != 0:
            raise ValueError(f"HIST_LEN={hist_len} 不能被 CNN_POOL_SIZE_1={cnn_pool_size_1} 整除。")
        pooled_len_1 = hist_len // cnn_pool_size_1
        if pooled_len_1 % cnn_pool_size_2 != 0:
            raise ValueError(
                f"HIST_LEN/{cnn_pool_size_1}={pooled_len_1} "
                f"不能被 CNN_POOL_SIZE_2={cnn_pool_size_2} 整除。"
            )
        pooled_len_2 = pooled_len_1 // cnn_pool_size_2

        padding = cnn_kernel_size // 2

        self.cnn_stream = nn.Sequential(
            nn.Conv1d(
                in_channels=c_in_hist,
                out_channels=cnn_filter_1,
                kernel_size=cnn_kernel_size,
                padding=padding,
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=cnn_pool_size_1),

            nn.Conv1d(
                in_channels=cnn_filter_1,
                out_channels=cnn_filter_2,
                kernel_size=cnn_kernel_size,
                padding=padding,
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=cnn_pool_size_2),
            nn.Flatten(),
        )

        self.gru1 = nn.GRU(
            input_size=c_in_hist,
            hidden_size=gru_hidden_1,
            batch_first=True,
        )
        self.gru2 = nn.GRU(
            input_size=gru_hidden_1,
            hidden_size=gru_hidden_2,
            batch_first=True,
        )

        cnn_flat_dim = cnn_filter_2 * pooled_len_2
        gru_flat_dim = gru_hidden_2 * hist_len
        fusion_dim = cnn_flat_dim + gru_flat_dim

        self.sam = SelfAttentionMechanism(
            input_dim=fusion_dim,
            reduction=sam_reduction,
        )

        self.forecaster = nn.Sequential(
            nn.Linear(fusion_dim, dense_hidden),
            nn.ReLU(),
            nn.Linear(dense_hidden, pred_len),
        )

    def forward(self, hist_x: torch.Tensor) -> torch.Tensor:
        # hist_x: [B, HIST_LEN, C]

        # CNN 分支
        x_cnn = hist_x.permute(0, 2, 1)          # [B, C, L]
        cnn_feat = self.cnn_stream(x_cnn)        # [B, D_cnn]

        # GRU 分支
        gru_out, _ = self.gru1(hist_x)           # [B, L, 32]
        gru_out, _ = self.gru2(gru_out)          # [B, L, 16]
        gru_feat = gru_out.reshape(gru_out.size(0), -1)

        # 融合 + SAM + 输出
        h = torch.cat([cnn_feat, gru_feat], dim=-1)
        h = self.sam(h)
        out = self.forecaster(h)                 # [B, pred_len]
        return out.unsqueeze(-1)
