"""PatchTST：onestep no321 核心算法。

核心：历史序列归一化、分块、通道独立 Transformer 与预测头。
输入 [B,24,C]，输出 [B,1,1]。
"""
from __future__ import annotations

import torch
import torch.nn as nn

EPS = 1e-5


class Transpose(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)


class PatchTSTEncoderLayer(nn.Module):
    """
    vanilla Transformer encoder + BatchNorm，贴近 PatchTST 原论文主干。
    输入: [B*M, N_patch, D_model]
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

        self.norm_attn = nn.Sequential(
            Transpose(1, 2),
            nn.BatchNorm1d(d_model),
            Transpose(1, 2),
        )
        self.norm_ffn = nn.Sequential(
            Transpose(1, 2),
            nn.BatchNorm1d(d_model),
            Transpose(1, 2),
        )

    def forward(self, x):
        attn_out, _ = self.self_attn(x, x, x, need_weights=False)
        x = x + self.dropout_attn(attn_out)
        x = self.norm_attn(x)

        ffn_out = self.ffn(x)
        x = x + self.dropout_ffn(ffn_out)
        x = self.norm_ffn(x)
        return x


class PatchTST_ST1(nn.Module):
    """
    历史主干：
    - patching
    - channel-independence
    - instance normalization
    - vanilla Transformer encoder
    - flatten + linear head

    输入：历史天气 + 历史出力 + 历史时间
    输出：未来1步 POWER
    不使用未来特征。
    """
    def __init__(
        self,
        c_in,
        target_idx,
        hist_len=24,
        pred_len=1,
        patch_len=6,
        stride=6,
        d_model=128,
        n_heads=8,
        e_layers=3,
        d_ff=256,
        dropout=0.1,
    ):
        super().__init__()
        self.c_in = c_in
        self.target_idx = target_idx
        self.hist_len = hist_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        self.n_patches = (hist_len - patch_len) // stride + 2
        if self.n_patches <= 0:
            raise ValueError("n_patches must be positive. Please check hist_len / patch_len / stride.")

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.encoder = nn.ModuleList([
            PatchTSTEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
            )
            for _ in range(e_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.n_patches * d_model, pred_len)

    def _instance_norm(self, x):
        mean = x.mean(dim=1, keepdim=True)  # [B,1,M]
        std = x.std(dim=1, keepdim=True, unbiased=False) + EPS
        x_norm = (x - mean) / std
        return x_norm, mean, std

    def _patchify(self, x):
        x = x.transpose(1, 2)  # [B, M, L]
        pad = x[:, :, -1:].repeat(1, 1, self.stride)
        x = torch.cat([x, pad], dim=-1)  # [B, M, L+stride]
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        return patches  # [B, M, N_patch, patch_len]

    def forward(self, x):
        """
        x: [B, HIST_LEN, C_in]
        return: [B, 1, 1]
        """
        B = x.size(0)

        x_norm, mean, std = self._instance_norm(x)
        patches = self._patchify(x_norm)  # [B,M,N,P]
        B, M, N, P = patches.shape

        patches = patches.reshape(B * M, N, P)
        z = self.patch_proj(patches) + self.pos_embed
        z = self.dropout(z)

        for layer in self.encoder:
            z = layer(z)

        z = z.view(B, M, N, self.d_model)
        z_target = z[:, self.target_idx, :, :]  # [B,N,D]

        out = self.head(z_target.reshape(B, -1))  # [B,1]

        target_mean = mean[:, 0, self.target_idx].unsqueeze(-1)
        target_std = std[:, 0, self.target_idx].unsqueeze(-1)
        out = out * target_std + target_mean

        return out.unsqueeze(-1)
