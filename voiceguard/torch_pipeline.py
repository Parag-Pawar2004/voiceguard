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


MID_LAYERS = (5, 6, 7, 8)


class WavToScoreV3(nn.Module):
    """v3: WavLM truncated to 8 layers, shared by an ensemble of DualBranch heads.

    wav [B, 64000] -> (mean logit over heads [B], mean attention over heads [B, 99])
    """

    def __init__(self, wavlm: nn.Module, heads: list[nn.Module]):
        super().__init__()
        self.wavlm, self.heads = wavlm, nn.ModuleList(heads)

    def forward(self, wav: torch.Tensor):
        hs = self.wavlm(wav, output_hidden_states=True).hidden_states
        q = torch.stack([hs[i] for i in SEQ_LAYERS], 0).mean(0)
        q = nn.functional.avg_pool1d(q.transpose(1, 2), 2).transpose(1, 2)            # [B, 99, 768]
        mid = torch.stack([torch.cat([hs[i].mean(1), hs[i].std(1)], -1) for i in MID_LAYERS], 1)  # [B, 4, 1536]
        outs = [h(q, mid, return_attn=True) for h in self.heads]
        score = torch.stack([o[0] for o in outs], 0).mean(0)
        attn = torch.stack([o[1] for o in outs], 0).mean(0)
        return score, attn


def build_v3(ckpt_paths: list[Path], n_layers: int = 8) -> WavToScoreV3:
    from transformers import WavLMModel

    from .ssl_models import DualBranch
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
    wavlm.encoder.layers = wavlm.encoder.layers[:n_layers]
    heads = []
    for p in ckpt_paths:
        h = DualBranch()
        h.load_state_dict(torch.load(p, map_location="cpu")["model"])
        heads.append(h.eval())
    return WavToScoreV3(wavlm, heads).eval()
