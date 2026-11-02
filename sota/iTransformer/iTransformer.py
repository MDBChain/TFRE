"""iTransformer：onestep no321 核心算法。

核心：变量 token 嵌入与跨变量 Transformer。输入 [B,24,C]，输出 [B,1,1]。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ITransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]，N 为变量数（token数）
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.dropout1(attn_out)

        x_norm = self.norm2(x)
        x = x + self.dropout2(self.ffn(x_norm))
        return x


class ITransformerST1(nn.Module):
    """
    iTransformer for 1h single-step forecasting.
    输入：历史天气 + 历史出力 + 历史时间
    输出：未来1步 POWER
    不使用未来特征。

    实现遵循论文主干思路：
    - 将输入从 [B, L, C] 转为 [B, C, L]，以变量为 token；
    - 用 Linear(seq_len -> d_model) 将每个变量整段历史映射为 variate token；
    - 在变量维上做 self-attention + FFN 编码；
    - 再将每个 token 投影到 pred_len，最后取目标通道 POWER 的输出。
    """
    def __init__(
        self,
        c_in: int,
        target_idx: int,
        seq_len: int = 24,
        pred_len: int = 1,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.c_in = c_in
        self.target_idx = target_idx
        self.seq_len = seq_len
        self.pred_len = pred_len

        self.token_embedding = nn.Linear(seq_len, d_model)
        self.input_dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList([
            ITransformerEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
            )
            for _ in range(e_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, HIST_LEN, C_in]
        return: [B, PRED_LEN, 1]
        """
        # 变量作为 token
        x = x.transpose(1, 2)                 # [B, C, L]
        x = self.token_embedding(x)           # [B, C, D]
        x = self.input_dropout(x)

        for layer in self.encoder:
            x = layer(x)

        x = self.final_norm(x)                # [B, C, D]
        out = self.projection(x)              # [B, C, P]
        out = out.permute(0, 2, 1)            # [B, P, C]
        target_out = out[:, :, self.target_idx:self.target_idx + 1]
        return target_out
