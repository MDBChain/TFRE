"""PTFNet：onestep no321 核心算法。

核心：分段嵌入、时间依赖与特征依赖融合。输入 [B,24,C]，输出 [B,1,1]。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SegmentEmbedding(nn.Module):
    """
    PTFNet 分段嵌入：
    输入:  [B, L, C]
    输出:  [B, C, N, D]
    其中 N = L / seg_len，D = d_model。
    """
    def __init__(self, seq_len: int, seg_len: int, d_model: int):
        super().__init__()
        if seq_len % seg_len != 0:
            raise ValueError(f"seq_len={seq_len} 必须能被 seg_len={seg_len} 整除。")

        self.seq_len = seq_len
        self.seg_len = seg_len
        self.num_segments = seq_len // seg_len
        self.d_model = d_model

        self.value_proj = nn.Linear(seg_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, self.num_segments, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        B, L, C = x.shape
        if L != self.seq_len:
            raise ValueError(f"SegmentEmbedding expects L={self.seq_len}, got L={L}")

        # [B, L, C] -> [B, C, N, S]
        x = x.permute(0, 2, 1).contiguous()
        x = x.view(B, C, self.num_segments, self.seg_len)

        # [B, C, N, S] -> [B, C, N, D]
        x = self.value_proj(x)
        x = x + self.pos_embed
        return x


class TemporalConvBlock(nn.Module):
    """
    PTFNet 时间依赖提取中的卷积映射模块。
    对 segment 维 N 做 1D 卷积，保持长度不变。
    """
    def __init__(self, d_half: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(d_half, d_half, kernel_size=kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(d_half, d_half, kernel_size=kernel_size, padding=padding)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_half)
        self.norm2 = nn.LayerNorm(d_half)
        self.proj = nn.Linear(d_half, d_half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*C, N, d_half]
        residual = x
        z = x.transpose(1, 2)                 # [B*C, d_half, N]
        z = self.conv1(z)
        z = self.act(z)
        z = self.dropout(z)
        z = self.conv2(z)
        z = z.transpose(1, 2)                 # [B*C, N, d_half]
        z = self.norm1(z + residual)

        residual = z
        z = self.proj(z)
        z = self.dropout(self.act(z))
        z = self.norm2(z + residual)
        return z


class TemporalDependencyModule(nn.Module):
    """
    PTFNet 时间依赖提取模块：
    对每个变量自身的 segment 序列建模，并在 embedding 维上拆分 odd/even 后交互。
    输入/输出: [B, C, N, D]
    """
    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model 必须为偶数，便于 PTFNet temporal split。")

        self.d_model = d_model
        self.d_half = d_model // 2
        self.rho = TemporalConvBlock(self.d_half, kernel_size=kernel_size, dropout=dropout)
        self.eta = TemporalConvBlock(self.d_half, kernel_size=kernel_size, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        # y: [B, C, N, D]
        B, C, N, D = y.shape
        z = y.reshape(B * C, N, D)

        f_even = z[..., 0::2]       # [B*C, N, D/2]
        f_odd = z[..., 1::2]        # [B*C, N, D/2]

        f_odd_new = f_odd + self.eta(f_even)
        f_even_new = f_even - self.rho(f_odd)

        out = torch.empty_like(z)
        out[..., 0::2] = f_even_new
        out[..., 1::2] = f_odd_new
        out = self.out_norm(out)
        out = out.reshape(B, C, N, D)
        return out


class InterFeatureDependencyModule(nn.Module):
    """
    PTFNet 特征依赖提取模块：
    对同一个 segment 下的全部变量做多头自注意力，显式学习变量间依赖。
    输入/输出: [B, C, N, D]
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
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
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        # y: [B, C, N, D]
        B, C, N, D = y.shape

        # 每个 segment 内跨特征注意力: [B, C, N, D] -> [B*N, C, D]
        z = y.permute(0, 2, 1, 3).contiguous().view(B * N, C, D)

        attn_out, _ = self.attn(z, z, z, need_weights=False)
        z = self.norm1(z + self.dropout(attn_out))

        mlp_out = self.mlp(z)
        z = self.norm2(z + mlp_out)

        z = z.view(B, N, C, D).permute(0, 2, 1, 3).contiguous()
        return z


class PTFEncoderLayer(nn.Module):
    """
    PTFNet Encoder Layer：
    temporal dependency 与 inter-feature dependency 并行提取，然后相加融合。
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        conv_kernel: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.temporal = TemporalDependencyModule(
            d_model=d_model,
            kernel_size=conv_kernel,
            dropout=dropout,
        )
        self.feature = InterFeatureDependencyModule(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.fuse_norm = nn.LayerNorm(d_model)
        self.fuse_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        y_time = self.temporal(y)
        y_feat = self.feature(y)

        out = y_time + y_feat
        out = self.fuse_norm(out)
        out = self.dropout(self.fuse_linear(out))
        return out


class PTFNetBackbone(nn.Module):
    """
    PTFNet 历史主干：
    - 只接收历史天气 + 历史出力 + 历史时间；
    - 不使用未来天气、未来时间、未来功率占位或 cross-attention；
    - 输出未来 pred_len 步的历史侧预测表征 [B, pred_len, C_in]。
    """
    def __init__(
        self,
        c_in: int,
        hist_len: int,
        pred_len: int,
        seg_len: int = 6,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 256,
        conv_kernel: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hist_len % seg_len != 0:
            raise ValueError(f"HIST_LEN={hist_len} 必须能被 SEG_LEN={seg_len} 整除。")

        self.c_in = c_in
        self.hist_len = hist_len
        self.pred_len = pred_len
        self.seg_len = seg_len
        self.d_model = d_model
        self.num_segments = hist_len // seg_len

        self.embedding = SegmentEmbedding(
            seq_len=hist_len,
            seg_len=seg_len,
            d_model=d_model,
        )

        self.encoder = nn.ModuleList([
            PTFEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                conv_kernel=conv_kernel,
                dropout=dropout,
            )
            for _ in range(e_layers)
        ])

        self.decoder = nn.Linear(self.num_segments * d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, hist_len, c_in]
        z = self.embedding(x)                 # [B, C, N, D]

        for layer in self.encoder:
            z = layer(z)                      # [B, C, N, D]

        B, C, N, D = z.shape
        z = z.reshape(B, C, N * D)            # [B, C, N*D]
        out = self.decoder(z)                 # [B, C, pred_len]
        out = out.permute(0, 2, 1).contiguous()
        return out


class PTFNet_ST1_NoFuture(nn.Module):
    """
    1h 单步预测无未来特征版本：
    - 主干输入：历史天气 + 历史出力 + 历史时间；
    - 主干方法：PTFNet；
    - 不使用未来天气、未来时间；
    - 不做 cross-attention，不做未来功率占位。
    """
    def __init__(
        self,
        c_in_hist: int,
        hist_len: int = 24,
        pred_len: int = 1,
        seg_len: int = 6,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 256,
        conv_kernel: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.backbone = PTFNetBackbone(
            c_in=c_in_hist,
            hist_len=hist_len,
            pred_len=pred_len,
            seg_len=seg_len,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            d_ff=d_ff,
            conv_kernel=conv_kernel,
            dropout=dropout,
        )

        self.hist_embed = nn.Sequential(
            nn.Linear(c_in_hist, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.output_proj = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hist_x: torch.Tensor) -> torch.Tensor:
        # hist_x: [B, 24, C_hist]
        hist_repr = self.backbone(hist_x)      # [B, 1, C_hist]
        hist_hidden = self.hist_embed(hist_repr)
        hist_hidden = self.dropout(hist_hidden)
        out = self.output_proj(hist_hidden)    # [B, 1, 1]
        return out
