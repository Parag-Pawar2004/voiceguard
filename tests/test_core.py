"""Fast unit tests: metric, features, augmentation, back-ends."""
import numpy as np
import pytest
import torch

from voiceguard.audio import CLIP_SAMPLES, fix_length, trim_silence
from voiceguard.augment import EVAL_CONDITIONS, codec, rawboost, random_train_augment
from voiceguard.features import lfcc
from voiceguard.metrics import compute_eer
from voiceguard.ssl_models import AttnPoolTransformer, OCSoftmax, WeightedLayerMLP

rng = np.random.default_rng(0)


def tone(seconds=2.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_eer_perfect_and_random():
    assert compute_eer(np.array([2.0, 3.0]), np.array([0.0, 1.0]))[0] == 0.0
    b, s = rng.normal(size=20000), rng.normal(size=20000)
    assert abs(compute_eer(b, s)[0] - 0.5) < 0.02


def test_eer_known_overlap():
    # two unit Gaussians 2 sigma apart -> EER = Phi(-1) = 15.87 %
    b, s = rng.normal(2, 1, 200000), rng.normal(0, 1, 200000)
    assert abs(compute_eer(b, s)[0] - 0.1587) < 0.005


def test_fix_length_and_trim():
    assert fix_length(np.ones(100, np.float32)).shape == (CLIP_SAMPLES,)
    assert fix_length(np.ones(100000, np.float32)).shape == (CLIP_SAMPLES,)
    x = np.r_[np.zeros(16000), tone(1.0), np.zeros(16000)].astype(np.float32)
    assert 15000 < len(trim_silence(x)) < 18000


def test_lfcc_shape_and_finite():
    f = lfcc(fix_length(tone()))
    assert tuple(f.shape) == (60, 401) and torch.isfinite(f).all()


@pytest.mark.parametrize("algo", [1, 2, 3, 5])
def test_rawboost(algo):
    x = tone()
    y = rawboost(x, np.random.default_rng(1), algo)
    assert y.shape == x.shape and np.isfinite(y).all() and not np.allclose(x, y)


@pytest.mark.parametrize("name", ["mp3", "opus", "aac", "gsm"])
def test_codec_roundtrip_is_aligned(name):
    x = tone()
    y = codec(x, name, 32)
    assert y.shape == x.shape
    assert np.corrcoef(x, y)[0, 1] > 0.9          # encoder delay removed


def test_eval_conditions_and_policy():
    x = tone()
    for f in EVAL_CONDITIONS.values():
        assert f(x, np.random.default_rng(0)).shape == x.shape
    y, tag = random_train_augment(x, np.random.default_rng(3))
    assert y.shape == x.shape and isinstance(tag, str)


def test_backends_and_ocsoftmax():
    m, a, oc = WeightedLayerMLP(), AttnPoolTransformer(), OCSoftmax()
    assert m(torch.randn(3, 13, 1536)).shape == (3,)
    e, w = a.embed(torch.randn(3, 99, 768), return_attn=True)
    assert w.shape == (3, 99) and torch.allclose(w.sum(1), torch.ones(3), atol=1e-5)
    s = oc.score(e)
    assert ((s >= -1) & (s <= 1)).all()
    assert oc(e, torch.tensor([1.0, 0.0, 1.0])).item() > 0
