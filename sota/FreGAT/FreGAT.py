"""FreGAT：onestep no321 核心算法。

核心：频域分带、频率图编码与频谱预测。单步 no321 设置 future_dim=0、pred_len=1；
输入 hist=[B,24,hist_dim]，输出 [B,1,1]。
"""
from __future__ import annotations

import torch
from torch import nn


class FrequencyGraphEncoder(nn.Module):
    """Eq.(11)-(15): per-variable spectral attention + shared low-rank graph.
    U/V are orthonormalized by differentiable reduced QR. Adjacency is NOT
    softmaxed: doing so would generally destroy the rank-K guarantee.
    """
    def __init__(self, channels, d_model, n_heads, rank, n_basis,
                 graph_depth, dropout):
        super().__init__()
        self.rank, self.graph_depth = min(rank, channels), graph_depth
        self.u = nn.Parameter(torch.randn(channels, self.rank) * 0.1)
        self.v = nn.Parameter(torch.randn(channels, self.rank) * 0.1)
        self.sigma_logits = nn.Parameter(torch.zeros(3, n_basis, self.rank))
        self.attn = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, 4*d_model,
                dropout, activation="gelu", batch_first=True, norm_first=False)
            for _ in range(3)])
        self.coefficients = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                          nn.Linear(d_model, n_basis)) for _ in range(3)])
        self.beta_logits = nn.Parameter(torch.zeros(3, graph_depth))
        self.ffn = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(4*d_model, d_model),
                          nn.Dropout(dropout)) for _ in range(3)])
        self.norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(3)])

    def forward(self, bands):
        u = torch.linalg.qr(self.u, mode="reduced").Q
        v = torch.linalg.qr(self.v, mode="reduced").Q
        outputs = []
        for b, h in enumerate(bands):
            batch, patches, channels, width = h.shape
            h = self.attn[b](h.permute(0, 2, 1, 3).reshape(
                batch*channels, patches, width))
            h = h.reshape(batch, channels, patches, width).permute(0, 2, 1, 3)
            alpha = torch.softmax(self.coefficients[b](h.mean(dim=2)), dim=-1)
            # Bounded nonnegative singular values are an explicit implementation choice.
            diagonal = alpha @ torch.sigmoid(self.sigma_logits[b])
            for depth in range(self.graph_depth):
                compressed = torch.einsum("ck,bncd->bnkd", v, h)
                propagated = torch.einsum("ck,bnkd->bncd",
                                          u, compressed * diagonal.unsqueeze(-1))
                beta = torch.sigmoid(self.beta_logits[b, depth])
                h = (1-beta)*h + beta*propagated
            outputs.append(self.norm[b](h + self.ffn[b](h)))
        return outputs


class FreGAT(nn.Module):
    """hist [B,L,C] -> PV [B,P,1]; no future PV placeholders or autoregression.
    321 future [B,P,F] enters ONLY the final time-domain output head.
    none321 accepts only None or [B,P,0] (nonempty future input is rejected).
    """
    def __init__(self, hist_dim, future_dim, power_index, pred_len, hist_len=24,
                 d_model=512, n_heads=8, layers=2, rank=12, n_basis=5,
                 graph_depth=2, freq_patch=2, dropout=0.1, future_hidden=64):
        super().__init__()
        if hist_len < 4 or pred_len < 1 or d_model % n_heads:
            raise ValueError("hist_len>=4; pred_len>=1; d_model must divide n_heads")
        if not 0 <= power_index < hist_dim:
            raise ValueError("invalid power_index")
        if min(rank, n_basis, graph_depth, freq_patch, layers, future_hidden) < 1:
            raise ValueError("model sizes must be positive")
        self.hist_dim, self.future_dim = hist_dim, future_dim
        self.power_index, self.pred_len, self.hist_len = power_index, pred_len, hist_len
        self.freq_patch = freq_patch
        # For real-valued input, unique nonnegative Fourier bins suffice.
        frequency_count = hist_len // 2 + 1
        q, rem = divmod(frequency_count, 3)
        self.band_sizes = [q + int(i < rem) for i in range(3)]
        counts = [(n + freq_patch - 1)//freq_patch for n in self.band_sizes]
        self.embedding = nn.ModuleList([
            nn.Sequential(nn.Linear(2*freq_patch, d_model), nn.LayerNorm(d_model))
            for _ in range(3)])
        self.position = nn.ParameterList([
            nn.Parameter(torch.randn(1, n, 1, d_model)*0.02) for n in counts])
        self.encoders = nn.ModuleList([
            FrequencyGraphEncoder(hist_dim, d_model, n_heads, rank, n_basis,
                                  graph_depth, dropout) for _ in range(layers)])
        # Decode the PV-node tokens to the target-length complex spectrum.
        # This head resolves the underspecified L->H mapping in the paper.
        self.output_bins = pred_len//2 + 1
        self.spectrum_head = nn.Linear(sum(counts)*d_model, 2*self.output_bins)
        imaginary_mask = torch.ones(self.output_bins)
        imaginary_mask[0] = 0  # DC has no imaginary component.
        if pred_len % 2 == 0:
            imaginary_mask[-1] = 0  # Real Nyquist coefficient for even H.
        self.register_buffer("imaginary_mask", imaginary_mask)
        if future_dim:
            self.future_embedding = nn.Sequential(
                nn.Linear(future_dim, future_hidden), nn.GELU(),
                nn.Linear(future_hidden, future_hidden), nn.GELU())
            self.output_head = nn.Linear(1 + future_hidden, 1)
        else:
            self.output_head = nn.Linear(1, 1)
        with torch.no_grad():
            self.output_head.weight[:, 0] = 1.
            self.output_head.bias.zero_()

    def historical_backbone(self, hist):
        if tuple(hist.shape[1:]) != (self.hist_len, self.hist_dim):
            raise ValueError("hist must be [B,hist_len,hist_dim]")
        # RevIN, non-affine; instance statistics are historical ONLY.
        mean = hist.mean(dim=1, keepdim=True).detach()
        std = (hist.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
        normalized = ((hist-mean)/std).transpose(1, 2)
        spectrum = torch.fft.rfft(normalized, dim=-1, norm="ortho")
        bands = []
        for b, z in enumerate(torch.split(spectrum, self.band_sizes, dim=-1)):
            pad = (-z.shape[-1]) % self.freq_patch
            if pad:
                z = torch.nn.functional.pad(z, (0, pad))
            z = z.unfold(-1, self.freq_patch, self.freq_patch)
            real_imag = torch.cat([z.real, z.imag], dim=-1).permute(0, 2, 1, 3)
            bands.append(self.embedding[b](real_imag) + self.position[b])
        for encoder in self.encoders:
            bands = encoder(bands)
        pv_tokens = torch.cat([h[:, :, self.power_index] for h in bands], dim=1)
        coefficients = self.spectrum_head(pv_tokens.flatten(1))
        real, imaginary = coefficients.chunk(2, dim=-1)
        complex_spectrum = torch.complex(real, imaginary*self.imaginary_mask)
        latent = torch.fft.irfft(complex_spectrum, n=self.pred_len,
                                 dim=-1, norm="ortho").unsqueeze(-1)
        return latent, mean[:, :, self.power_index:self.power_index+1], std[:, :, self.power_index:self.power_index+1]

    def forward(self, hist, future=None):
        latent, mean, std = self.historical_backbone(hist)
        if self.future_dim:
            if future is None or tuple(future.shape) != (
                    hist.shape[0], self.pred_len, self.future_dim):
                raise ValueError("321 requires future[B,P,future_dim], WITHOUT POWER")
            latent = torch.cat([latent, self.future_embedding(future)], dim=-1)
        elif future is not None and (future.ndim != 3 or tuple(future.shape) != (
                hist.shape[0], self.pred_len, 0)):
            raise ValueError("none321 forbids nonempty future features")
        return self.output_head(latent)*std + mean
