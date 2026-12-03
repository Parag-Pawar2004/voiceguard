"""PyTorch version of the deployed v2 network (used for training-time parity and ONNX export)."""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from .ssl_models import AttnPoolTransformer, OCSoftmax

SEQ_LAYERS = (1, 2, 3, 4)


class WavToScore(nn.Module):
    """The whole network in one module (what gets exported to ONNX)."""

    def __init__(self, wavlm: nn.Module, backend: AttnPoolTransformer, oc: OCSoftmax):
        super().__init__()
        self.wavlm, self.backend, self.oc = wavlm, backend, oc

    def forward(self, wav: torch.Tensor):                       # [B, 64000]
        hs = self.wavlm(wav, output_hidden_states=True).hidden_states
        q = torch.stack([hs[i] for i in SEQ_LAYERS], 0).mean(0)  # [B, 199, 768]
        q = nn.functional.avg_pool1d(q.transpose(1, 2), 2).transpose(1, 2)
        emb, attn = self.backend.embed(q, return_attn=True)
        return self.oc.score(emb), attn                          # [B], [B, 99]


def build_torch_model(ckpt_path: Path) -> WavToScore:
    from transformers import WavLMModel
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
    wavlm = copy.deepcopy(wavlm)
    wavlm.encoder.layers = wavlm.encoder.layers[:max(SEQ_LAYERS)]
    ck = torch.load(ckpt_path, map_location="cpu")
    backend, oc = AttnPoolTransformer(), OCSoftmax()
    backend.load_state_dict(ck["model"])
    oc.load_state_dict(ck["oc"])
    return WavToScore(wavlm, backend, oc).eval()
