"""N-SWR：onestep no321 核心算法。

核心：特征注意力、时序注意力及 LSTM 自回归解码。
单步 no321 设置 future_dim=0、pred_len=1；输入 [B,24,hist_dim]，输出 [B,1,1]。
"""
from __future__ import annotations

import torch
from torch import nn


class FeatureAttention(nn.Module):
    """特征维注意力：上一编码器隐藏状态作query，当时各变量作key/value。

    1x1 Conv投影 + tanh + softmax；逐变量加权保持输入维数（Fig.7）。
    原文Eq.(4)未完整说明激活/维度，tanh和逐变量bias为明确的实现选择。
    """
    def __init__(self, channels, hidden, attention_dim):
        super().__init__()
        self.key = nn.Conv1d(1, attention_dim, 1)
        self.query = nn.Linear(hidden, attention_dim, bias=False)
        self.feature_bias = nn.Parameter(torch.zeros(1, attention_dim, channels))
        self.score = nn.Conv1d(attention_dim, 1, 1, bias=False)

    def forward(self, x, query):
        logits = self.score(torch.tanh(self.key(x.unsqueeze(1))
                 + self.query(query).unsqueeze(-1) + self.feature_bias)).squeeze(1)
        weights = torch.softmax(logits, dim=-1)
        return x * weights


class TemporalAttention(nn.Module):
    def __init__(self, encoder_hidden, decoder_hidden, attention_dim):
        super().__init__()
        self.key = nn.Conv1d(encoder_hidden, attention_dim, 1)
        self.query = nn.Linear(decoder_hidden, attention_dim, bias=False)
        self.score = nn.Conv1d(attention_dim, 1, 1, bias=False)

    def forward(self, memory, projected_keys, query):
        scores = self.score(torch.tanh(projected_keys
                    + self.query(query).unsqueeze(-1))).squeeze(1)
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), memory).squeeze(1)


class YaoNSWR(nn.Module):
    """输入 hist[B,H,Cw+1+8], future[B,P,Cw+8] 或[B,P,0]；输出[B,P,1]。

    不接受未来真实功率。训练、验证和推理均为free-running自回归解码。
    用预测功率反馈不等于未来真实功率占位。
    """
    def __init__(self, hist_dim, future_dim, power_index, pred_len,
                 encoder_hidden=64, decoder_hidden=128, layers=2, attention_dim=64):
        super().__init__()
        self.pred_len, self.future_dim = pred_len, future_dim
        self.hist_dim, self.power_index = hist_dim, power_index
        self.eh, self.dh, self.layers = encoder_hidden, decoder_hidden, layers
        self.feature_attention = FeatureAttention(hist_dim, encoder_hidden, attention_dim)
        self.encoder = nn.ModuleList([nn.LSTMCell(hist_dim if i == 0 else encoder_hidden,
                                    encoder_hidden) for i in range(layers)])
        self.decoder = nn.ModuleList([nn.LSTMCell(encoder_hidden + 1 + future_dim
                           if i == 0 else decoder_hidden, decoder_hidden) for i in range(layers)])
        self.bridge_h = nn.ModuleList([nn.Linear(encoder_hidden, decoder_hidden) for _ in range(layers)])
        self.bridge_c = nn.ModuleList([nn.Linear(encoder_hidden, decoder_hidden) for _ in range(layers)])
        self.temporal_attention = TemporalAttention(encoder_hidden, decoder_hidden, attention_dim)
        self.head = nn.Linear(decoder_hidden, 1)

    def forward(self, hist, future=None):
        if hist.ndim != 3 or hist.shape[-1] != self.hist_dim:
            raise ValueError("hist必须为[B,H,hist_dim]")
        batch = hist.shape[0]
        if self.future_dim:
            if future is None or tuple(future.shape) != (batch, self.pred_len, self.future_dim):
                raise ValueError("321的future维度不匹配")
        # none321完全忽略传入的future；不会隐式读未来天气/时间。
        hs = [hist.new_zeros(batch, self.eh) for _ in range(self.layers)]
        cs = [hist.new_zeros(batch, self.eh) for _ in range(self.layers)]
        memory = []
        for t in range(hist.shape[1]):
            current = self.feature_attention(hist[:, t], hs[-1])
            for i, cell in enumerate(self.encoder):
                hs[i], cs[i] = cell(current, (hs[i], cs[i]))
                current = hs[i]
            memory.append(hs[-1])
        memory = torch.stack(memory, dim=1)
        dh = [torch.tanh(layer(h)) for layer, h in zip(self.bridge_h, hs)]
        dc = [torch.tanh(layer(c)) for layer, c in zip(self.bridge_c, cs)]
        keys = self.temporal_attention.key(memory.transpose(1, 2))
        previous_pv = hist[:, -1, self.power_index:self.power_index + 1]
        predictions = []
        for t in range(self.pred_len):
            context = self.temporal_attention(memory, keys, dh[-1])
            inputs = [context, previous_pv]
            if self.future_dim:
                inputs.append(future[:, t])
            current = torch.cat(inputs, dim=-1)
            for i, cell in enumerate(self.decoder):
                dh[i], dc[i] = cell(current, (dh[i], dc[i]))
                current = dh[i]
            previous_pv = self.head(dh[-1])
            predictions.append(previous_pv)
        return torch.stack(predictions, dim=1)
