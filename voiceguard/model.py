"""Light CNN (LCNN) with Max-Feature-Map activations.

Adapted from the LFCC-LCNN countermeasure used as an official ASVspoof 2021
baseline (Wang & Yamagishi, 2021; Lavrentyeva et al., 2019). Input is an LFCC
matrix [B, 60, frames]; output is one logit per utterance where a higher value
means "more likely bona fide (real human speech)".
"""
from __future__ import annotations

import torch
from torch import nn


class MFM(nn.Module):
    """Max-Feature-Map: split channels in half and keep the element-wise max."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = torch.chunk(x, 2, dim=1)
        return torch.max(a, b)


def conv_mfm(cin: int, cout: int, k: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, 2 * cout, k, padding=k // 2), MFM())


class LCNN(nn.Module):
    def __init__(self, n_feats: int = 60, dropout: float = 0.5):
        super().__init__()
        self.input_norm = nn.InstanceNorm2d(1)  # per-utterance feature normalisation
        self.body = nn.Sequential(
            conv_mfm(1, 32, 5), nn.MaxPool2d(2),
            conv_mfm(32, 32, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 48, 3), nn.MaxPool2d(2), nn.BatchNorm2d(48),
            conv_mfm(48, 48, 1), nn.BatchNorm2d(48),
            conv_mfm(48, 64, 3), nn.MaxPool2d(2),
            conv_mfm(64, 64, 1), nn.BatchNorm2d(64),
            conv_mfm(64, 32, 3), nn.BatchNorm2d(32),
            conv_mfm(32, 32, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 32, 3), nn.MaxPool2d(2),
        )
        freq_out = n_feats // 16  # four 2x2 pools: 60 -> 3
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(32 * freq_out, 160), MFM_1d(),
            nn.BatchNorm1d(80),
            nn.Linear(80, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x.unsqueeze(1))      # [B, 1, 60, T]
        h = self.body(x)                          # [B, 32, 3, T/16]
        h = h.mean(dim=3).flatten(1)              # average over time
        return self.head(h).squeeze(1)


class MFM_1d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = torch.chunk(x, 2, dim=1)
        return torch.max(a, b)
