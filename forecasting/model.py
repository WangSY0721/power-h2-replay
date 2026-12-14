"""PatchTST-style reimplementation, NOT the exact official PatchTST benchmark.

Shared channel-independent patch encoders, LayerNorm Transformer, bounded
ordered quantiles. Optional multi-scale branches and context channel mixing.
The differences from official PatchTST are documented in README.md.
"""
import torch
from torch import nn


class PatchQuantile(nn.Module):
    def __init__(self, context=168, horizon=24, patch_lengths=(16,),
                 d_model=64, heads=4, layers=2, dropout=0.1,
                 quantiles=(0.1, 0.5, 0.9), channel_mixing=False,
                 level_context=False, **unused):
        super().__init__()
        if heads < 1 or d_model < 1 or d_model % heads or not patch_lengths or any(p < 1 or p > context for p in patch_lengths):
            raise ValueError('Invalid heads or patch lengths')
        if list(quantiles) != sorted(set(quantiles)) or not all(0 < q < 1 for q in quantiles):
            raise ValueError('Quantiles must be unique, ordered and in (0,1)')
        self.context, self.horizon, self.nq = context, horizon, len(quantiles)
        self.patches = tuple(patch_lengths)
        self.projections, self.encoders, self.positions, self.readouts = (
            nn.ModuleList(), nn.ModuleList(), nn.ParameterList(), nn.ModuleList())
        for p in self.patches:
            n = (context - p) // max(1, p // 2) + 1
            self.projections.append(nn.Linear(p, d_model))
            self.positions.append(nn.Parameter(torch.randn(1, n, d_model) * 0.02))
            layer = nn.TransformerEncoderLayer(d_model, heads, 4*d_model, dropout,
                                               activation='gelu', batch_first=True)
            self.encoders.append(nn.TransformerEncoder(layer, layers))
            self.readouts.append(nn.Linear(n*d_model, d_model))
        self.mix = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True) if channel_mixing else None
        self.level = nn.Linear(3, d_model) if level_context else None
        self.head = nn.Linear(d_model * len(self.patches), horizon * self.nq)

    def forward(self, x):
        b, context, channels = x.shape
        if context != self.context or channels < 4:
            raise ValueError("Input must match the configured context and contain four wind/solar channels")
        x = x.transpose(1, 2)
        mean = x.mean(-1, keepdim=True)
        scale = x.var(-1, unbiased=False, keepdim=True).add(1e-5).sqrt()
        z = (x - mean) / scale
        level = None
        if self.level is not None:
            level = self.level(torch.cat((mean, scale, x[..., -1:]), dim=-1))
        features = []
        for p, projection, position, encoder, readout in zip(
                self.patches, self.projections, self.positions, self.encoders, self.readouts):
            stride = max(1, p // 2)
            offset = (context - p) % stride if self.level is not None else 0
            patches = z[..., offset:].unfold(-1, p, stride).reshape(b * channels, -1, p)
            f = readout(encoder(projection(patches) + position).flatten(1)).reshape(b, channels, -1)
            if level is not None:
                f = f + level
            if self.mix is not None:
                f = f + self.mix(f, f, f, need_weights=False)[0]
            features.append(f)
        raw = self.head(torch.cat(features, -1)).reshape(b, channels, self.horizon, self.nq)
        # Non-crossing, bounded quantiles without sorting predictions post hoc.
        increments = torch.nn.functional.softplus(raw)
        u = increments.cumsum(-1) / (1 + increments.sum(-1, keepdim=True))
        return u[:, :4].permute(0, 2, 1, 3)


def pinball(prediction, target, quantiles):
    q = prediction.new_tensor(quantiles)
    error = target.unsqueeze(-1) - prediction
    return torch.maximum(q * error, (q-1) * error).mean()
