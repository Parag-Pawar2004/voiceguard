"""Back-ends on top of frozen WavLM-Base+ representations.

WeightedLayerMLP  - SUPERB-style learnable softmax weights over the 13 layers'
                    pooled statistics, then a small MLP.
AttnPoolTransformer - frame sequence -> 2-layer Transformer encoder ->
                    attentive statistics pooling (ASP). The attention weights
                    say which moments of the clip drove the decision.
OCSoftmax         - one-class softmax loss (Zhang, Jiang & Duan, IEEE SPL 2021):
                    compacts bona fide embeddings around one direction and
                    pushes every spoof away by a margin, instead of modelling
                    "spoof" as one class. Built for generalising to unseen attacks.
All models return a score where higher = more likely bona fide.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class WeightedLayerMLP(nn.Module):
    def __init__(self, n_layers: int = 13, dim: int = 1536, hidden: int = 256, emb: int = 128):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(hidden, emb))
        self.out = nn.Linear(emb, 1)

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, 0)

    def embed(self, pooled: torch.Tensor) -> torch.Tensor:          # [B, 13, 1536]
        x = (self.layer_weights()[None, :, None] * pooled).sum(1)
        return self.net(x)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.out(self.embed(pooled)).squeeze(1)


class AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 64):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(dim, bottleneck), nn.Tanh(), nn.Linear(bottleneck, 1))

    def forward(self, h: torch.Tensor):                             # [B, T, D]
        w = torch.softmax(self.att(h).squeeze(-1), dim=1)          # [B, T]
        mu = (w[..., None] * h).sum(1)
        sd = ((w[..., None] * (h - mu[:, None]) ** 2).sum(1)).clamp_min(1e-6).sqrt()
        return torch.cat([mu, sd], -1), w


class AttnPoolTransformer(nn.Module):
    def __init__(self, in_dim: int = 768, d: int = 128, layers: int = 2, heads: int = 4, emb: int = 128,
                 max_len: int = 128):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(0.1), nn.Linear(in_dim, d))
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.pool = AttentiveStatsPool(d)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, emb))
        self.out = nn.Linear(emb, 1)

    def embed(self, seq: torch.Tensor, return_attn: bool = False):  # [B, T, 768]
        h = self.proj(seq) + self.pos[:, :seq.shape[1]]
        h = self.encoder(h)
        z, w = self.pool(h)
        e = self.head(z)
        return (e, w) if return_attn else e

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.out(self.embed(seq)).squeeze(1)


class OCSoftmax(nn.Module):
    """score = cos(w, e); loss = softplus(alpha * (m_real - s)) for bona fide,
    softplus(alpha * (s - m_fake)) for spoof."""

    def __init__(self, emb: int = 128, m_real: float = 0.9, m_fake: float = 0.2, alpha: float = 20.0):
        super().__init__()
        self.w = nn.Parameter(torch.randn(1, emb) * 0.25)
        self.m_real, self.m_fake, self.alpha = m_real, m_fake, alpha

    def score(self, e: torch.Tensor) -> torch.Tensor:
        return F.cosine_similarity(e, self.w, dim=1)

    def forward(self, e: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        s = self.score(e)
        margin = torch.where(y > 0.5, self.m_real - s, s - self.m_fake)
        return F.softplus(self.alpha * margin).mean()


class DualBranch(nn.Module):
    """v3: early-layer attention branch + middle-layer statistics branch.

    The layer probe showed spoofing evidence peaks in WavLM layers 1-3 on
    ASVspoof but in layers 5-6 on real-world deepfakes. This model reads both:
      seq  [B, 99, 768]    mean of layers 1-4, 2x time-pooled -> AttnPoolTransformer
      mid  [B, 4, 1536]    mean+std over time of layers 5-8   -> learned layer weights + MLP
    The two 128-d embeddings are concatenated and classified (higher = bona fide).
    """

    def __init__(self, n_mid: int = 4, emb: int = 128):
        super().__init__()
        self.seq = AttnPoolTransformer(emb=emb)
        self.mid_logits = nn.Parameter(torch.zeros(n_mid))
        self.mid = nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.2), nn.Linear(1536, 256), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(256, emb))
        self.head = nn.Sequential(nn.LayerNorm(2 * emb), nn.Dropout(0.2), nn.Linear(2 * emb, 1))

    def forward(self, seq: torch.Tensor, mid: torch.Tensor, return_attn: bool = False):
        e1, attn = self.seq.embed(seq, return_attn=True)
        w = torch.softmax(self.mid_logits, 0)
        e2 = self.mid((w[None, :, None] * mid).sum(1))
        logit = self.head(torch.cat([e1, e2], -1)).squeeze(1)
        return (logit, attn) if return_attn else logit


class SeqOnly(nn.Module):
    """Ablation: the attention branch alone (v2 architecture, BCE)."""

    def __init__(self):
        super().__init__()
        self.seq = AttnPoolTransformer()

    def forward(self, seq: torch.Tensor, mid: torch.Tensor | None = None, return_attn: bool = False):
        e, attn = self.seq.embed(seq, return_attn=True)
        logit = self.seq.out(e).squeeze(1)
        return (logit, attn) if return_attn else logit
