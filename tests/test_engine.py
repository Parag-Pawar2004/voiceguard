"""Runtime logic tests with a scripted network, so they run without model files."""
import numpy as np
import pytest

from voiceguard.agent import TriageAgent
from voiceguard.audio import CLIP_SAMPLES, SR
from voiceguard.engine import Engine, Stream
from voiceguard.forensics import measure, pitch

CFG = {"version": "test", "operating_points": {"balanced": 0.0, "strict": 1.0, "paranoid": 2.0}, "platt": {"a": 1, "b": 0},
       "frame_platt": {"a": 1, "b": 0}, "review_band": [-0.3, 0.3], "agent": {"clear_band": [-2, 2]},
       "localisation": {"smooth_s": 0.2, "threshold": 0.5, "merge_s": 0.2, "min_s": 0.2, "report_s": 0.3, "whole_fraction": 0.8}}


def speech(seconds, amp=0.3, seed=0):
    """Voiced, amplitude-modulated signal: enough for the quality checks to accept it."""
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 15)) * (0.55 + 0.45 * np.sin(2 * np.pi * 3 * t)) ** 3
    return (amp * x / np.abs(x).max() + 1e-4 * np.random.default_rng(seed).standard_normal(len(t))).astype(np.float32)


def network(score, marker=None):
    """Frames are 'fake' (-6) wherever the audio carries a DC marker."""
    def run(x):
        n = x.shape[1] // 320 - 1
        f = np.full(n, 6.0)
        if marker is not None:
            dc = x[0, :n * 320].reshape(n, 320).mean(1)
            f[dc > marker] = -6
        return score, f
    return run


def test_scan_covers_whole_recording():
    e = Engine(network(1.0), CFG)
    for sec in (0.7, 4.0, 4.1, 11.3, 65.0):
        _, wins, frames = e.scan(speech(sec))
        assert wins[0]["start"] == 0 and abs(wins[-1]["end"] - sec) < 0.03
        assert len(frames) == int(np.ceil(int(sec * SR) / 320))


def test_partial_segment_is_located():
    x = speech(12)
    x[5 * SR:7 * SR] += 0.5
    r = Engine(network(3.0, marker=0.3), CFG).analyse(x)
    assert r.verdict == "partial" and len(r.segments) == 1
    assert abs(r.segments[0].start - 5) < 0.15 and abs(r.segments[0].end - 7) < 0.15


@pytest.mark.parametrize("score,mode,want", [(3, "balanced", "real"), (-3, "balanced", "fake"), (0.1, "balanced", "uncertain"),
                                             (0.8, "balanced", "real"), (0.8, "strict", "fake"), (1.5, "paranoid", "fake")])
def test_verdicts_and_modes(score, mode, want):
    assert Engine(network(score), CFG).analyse(speech(5), mode).verdict == want


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        Engine(network(1), CFG).analyse(speech(4), "loose")


def test_stream_emits_once_per_hop_for_any_chunk_size():
    x = speech(6)
    for chunk in (160, 4000, 24000, len(x)):
        s = Stream(Engine(network(2.0), CFG), hop_s=0.5)
        got = [m for i in range(0, len(x), chunk) for m in s.push(x[i:i + chunk])]
        assert [m["t"] for m in got] == [1.0 + 0.5 * k for k in range(11)]
        assert all(m["verdict"] == "real" for m in got)


@pytest.mark.parametrize("score,action,calls", [(5, "allow", 1), (-5, "block", 1), (0.0, "review", 2)])
def test_agent_actions(score, action, calls):
    d = TriageAgent(Engine(network(score), CFG)).run(speech(3.5))
    assert d.action == action and len(d.steps) == calls and d.reason


def test_agent_sends_poor_audio_to_review():
    d = TriageAgent(Engine(network(9), CFG)).run(np.random.default_rng(0).standard_normal(3 * SR).astype(np.float32) * 0.1)
    assert d.action == "review"


def test_agent_never_allows_spliced_audio():
    x = speech(10)
    x[3 * SR:5 * SR] += 0.5
    d = TriageAgent(Engine(network(4.0, marker=0.3), CFG)).run(x)
    assert d.action == "block" and d.segments


def test_measurements():
    m = measure(speech(4))
    assert m["voiced_pct"] > 50 and m["clipping_pct"] == 0 and m["pitch_std_semitones"] < 0.5
    f = pitch(speech(2))
    assert abs(np.median(f[f > 0]) - 120) < 3
    assert measure(np.clip(speech(3) * 20, -1, 1))["clipping_pct"] > 10
    assert measure(np.zeros(CLIP_SAMPLES))["snr_db"] == 0


def test_mcp_tools_stay_inside_root(tmp_path, monkeypatch):
    import soundfile as sf

    from voiceguard import mcp_server
    monkeypatch.setenv("VOICEGUARD_ROOT", str(tmp_path))
    monkeypatch.setattr(mcp_server, "_engine", Engine(network(5), CFG))
    sf.write(tmp_path / "a.wav", speech(3), SR)
    assert mcp_server.detect_voice_deepfake("a.wav")["verdict"] == "real"
    assert mcp_server.triage_recording("a.wav")["action"] == "allow"
    for bad in ("../a.wav", "/etc/passwd", "missing.wav"):
        with pytest.raises(ValueError):
            mcp_server.detect_voice_deepfake(bad)
