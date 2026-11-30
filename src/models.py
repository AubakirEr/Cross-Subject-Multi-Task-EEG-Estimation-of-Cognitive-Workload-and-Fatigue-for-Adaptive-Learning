"""EEGNet (Lawhern et al., 2018) encoder, single-task and multi-task networks.

EEGNet-8,2: F1 = 8 temporal filters (kernel 64 = 0.5 s at 128 Hz), depth multiplier D = 2
spatial (depthwise) filters per temporal filter, F2 = 16 separable filters, dropout 0.25.
Input: (batch, 1, channels, samples). For 58 channels x 512 samples the encoder outputs
F2 x (512 / 32) = 256 features.

Multi-task model: one shared encoder + two linear heads
  workload head -> 3 classes (0/1/2-back), fatigue head -> 2 classes (start/end of PVT).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MaxNormLinear(nn.Linear):
    def __init__(self, *a, max_norm=0.25, **k):
        super().__init__(*a, **k)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, 2, 0, self.max_norm)
        return super().forward(x)


class MaxNormConv2d(nn.Conv2d):
    def __init__(self, *a, max_norm=1.0, **k):
        super().__init__(*a, **k)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, 2, 0, self.max_norm)
        return super().forward(x)


class EEGNetEncoder(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, F1=8, D=2, F2=16, kernel_length=64,
                 dropout=0.25):
        super().__init__()
        # explicit "same" padding (even kernels need asymmetric padding: left k//2-1, right k//2)
        self.block1 = nn.Sequential(
            nn.ZeroPad2d((kernel_length // 2 - 1, kernel_length // 2, 0, 0)),
            nn.Conv2d(1, F1, (1, kernel_length), bias=False),
            nn.BatchNorm2d(F1),
            MaxNormConv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False, max_norm=1.0),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.ZeroPad2d((7, 8, 0, 0)),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        self.out_dim = F2 * (n_samples // 32)

    def forward(self, x):
        return self.block2(self.block1(x)).flatten(1)


class EEGNet(nn.Module):
    """Single-task EEGNet."""

    def __init__(self, n_channels, n_samples, n_classes, **kw):
        super().__init__()
        self.encoder = EEGNetEncoder(n_channels, n_samples, **kw)
        self.head = MaxNormLinear(self.encoder.out_dim, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x))


class MultiTaskEEGNet(nn.Module):
    """Shared EEGNet encoder + workload head + fatigue head."""

    def __init__(self, n_channels, n_samples, n_workload=3, n_fatigue=2, **kw):
        super().__init__()
        self.encoder = EEGNetEncoder(n_channels, n_samples, **kw)
        self.head_workload = MaxNormLinear(self.encoder.out_dim, n_workload)
        self.head_fatigue = MaxNormLinear(self.encoder.out_dim, n_fatigue)

    def forward(self, x):
        z = self.encoder(x)
        return self.head_workload(z), self.head_fatigue(z)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
