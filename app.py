"""VoiceGuard v2 demo (Gradio).

Run:  python app.py  ->  http://127.0.0.1:7860
Uses the ONNX Runtime INT8 model (models/v2) and, for comparison, the v1 LFCC-LCNN.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from voiceguard.audio import CLIP_SAMPLES, SR, fix_length  # noqa: E402
from voiceguard.augment import EVAL_CONDITIONS  # noqa: E402
from voiceguard.features import lfcc  # noqa: E402
from voiceguard.inference import VoiceGuardV2  # noqa: E402
from voiceguard.model import LCNN  # noqa: E402

ROOT = Path(__file__).parent
R2 = ROOT / "results/v2"
V2 = VoiceGuardV2.onnx(int8=True)
V1 = LCNN()
V1.load_state_dict(torch.load(ROOT / "checkpoints/lcnn_raw_s0.pt", map_location="cpu")["state_dict"])
V1.eval()
V1_TH = json.load(open(ROOT / "results/thresholds.json"))["lcnn_raw"]["threshold"]
FINAL = json.load(open(R2 / "final.json"))

CHANNELS = {
    "None (as uploaded)": None,
    "Phone call (GSM, 8 kHz)": "gsm_phone",
    "MP3, 32 kbps": "mp3_32k",
    "Opus, 16 kbps (WhatsApp-like)": "opus_16k",
    "Background noise, 10 dB SNR": "noise_10dB",
}


def to_mono_16k(sr: int, audio: np.ndarray) -> np.ndarray:
    x = audio.astype(np.float32)
    if np.issubdtype(audio.dtype, np.integer):
        x /= np.iinfo(audio.dtype).max
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


@torch.no_grad()
def v1_verdict(wav):
    starts = list(range(0, max(1, len(wav) - CLIP_SAMPLES + 1), SR * 2))
    s = V1(lfcc(np.stack([fix_length(wav, offset=st) for st in starts]))).numpy().mean() - V1_TH
    return "real" if s > 0 else "fake"


def analyse(audio, channel):
    if audio is None:
        raise gr.Error("Upload or record an audio clip first.")
    wav = to_mono_16k(*audio)[:60 * SR]
    if len(wav) < SR // 2:
        raise gr.Error("Please use at least 1 second of speech.")
    cond = CHANNELS[channel]
    if cond:
        wav = EVAL_CONDITIONS[cond](wav, np.random.default_rng(0))
    t0 = time.perf_counter()
    r = V2(wav)
    ms = 1000 * (time.perf_counter() - t0)
    v1 = v1_verdict(wav)
    conf = abs(r.p_real - 0.5) * 2
    band = "high" if conf > 0.8 else "medium" if conf > 0.4 else "low"
    headline = "Likely REAL human speech" if r.verdict == "real" else "Likely AI-GENERATED speech"
    md = (f"### {headline}\n"
          f"- **P(real) = {r.p_real:.2f}** (calibrated on ASVspoof dev), confidence: {band}\n"
          f"- Channel simulated: {channel}\n"
          f"- v1 LFCC-LCNN says: **{v1}** {'(agrees)' if v1 == r.verdict else '(disagrees)'}\n"
          f"- {len(r.windows)} window(s) of 4 s, {ms:.0f} ms on CPU with ONNX Runtime INT8 "
          f"({len(wav) / SR / (ms / 1000):.0f}x real time)\n\n"
          "Trained on ASVspoof 2019 LA (2019-era TTS / voice conversion). On real-world deepfakes "
          f"(In-the-Wild) its EER is {FINAL['tests']['itw']['eer']:.1f}%. Treat the output as evidence, not proof.")
    return {"Real": r.p_real, "AI-generated": 1 - r.p_real}, plot(wav, r), md, (SR, wav)


def plot(wav, r):
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    t = np.arange(len(wav)) / SR
    ax = axes[0]
    ax.plot(t, wav, lw=0.35, color="#3b6ea8")
    ymax = np.abs(wav).max() + 1e-6
    ax.imshow(r.saliency[None, :len(r.saliency_t)], aspect="auto", cmap="Oranges", alpha=0.55,
              extent=[0, r.saliency_t[-1] + 0.04, -ymax, ymax], vmin=0, vmax=1)
    ax.set(title="Waveform with model attention (darker orange = moments that drove the decision)", yticks=[])
    ax = axes[1]
    for w in r.windows:
        c = "#2e8b57" if w["p_real"] >= 0.5 else "#c0392b"
        ax.hlines(w["p_real"], w["start"], w["end"], color=c, lw=5, alpha=0.8)
    ax.axhline(0.5, color="black", lw=0.8, ls=":")
    ax.set(ylim=(0, 1), ylabel="P(real)", xlabel="seconds", title="Calibrated P(real) per 4 s window")
    ax.set_xlim(0, max(len(wav) / SR, 4))
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def bench_tab():
    rob = pd.read_csv(R2 / "robustness.csv").rename(columns={"Unnamed: 0": "system"})
    dep = pd.read_csv(R2 / "deployment.csv")
    t = FINAL["tests"]
    gr.Markdown(
        "### Deployed model: WavLM-Base+ (layers 1-4) + attention back-end + OC-Softmax, trained with RawBoost/codec augmentation\n"
        "| Test set | EER v2 (95% CI) | EER v1 LCNN | ECE (calibration) |\n|---|---|---|---|\n" +
        "".join(f"| {n} | **{t[k]['eer']:.2f}%** ({t[k]['ci95'][0]:.1f}-{t[k]['ci95'][1]:.1f}) | {t[k]['lcnn_v1_eer']:.2f}% | {t[k]['ece']:.3f} |\n"
                for k, n in [("eval", "ASVspoof 2019 LA eval (unseen attacks)"), ("eval_gsm_phone", "eval through GSM phone codec"),
                             ("eval_mp3_32k", "eval through MP3 32 kbps"), ("eval_trimmed", "eval, silence removed"),
                             ("itw", "In-the-Wild (real celebrity deepfakes)")]))
    gr.Image(str(R2 / "robustness_heatmap.png"), label="EER by condition (lower is better)")
    gr.Dataframe(rob, label="Robustness matrix, EER %", interactive=False)
    with gr.Row():
        gr.Image(str(R2 / "layer_probe.png"), label="Layer-wise probing of WavLM")
        gr.Image(str(R2 / "reliability.png"), label="Calibration")
    gr.Image(str(R2 / "per_attack.png"), label="Per-attack EER")
    gr.Dataframe(dep, label="Deployment: accuracy parity and CPU latency per 4 s window", interactive=False)


examples = [[str(p), "None (as uploaded)"] for p in sorted((ROOT / "assets/examples").glob("*.wav"))]

with gr.Blocks(title="VoiceGuard v2: voice deepfake detector") as demo:
    gr.Markdown("# VoiceGuard v2: voice deepfake detector\n"
                "Self-supervised WavLM features, an attention back-end trained with One-Class Softmax, "
                "RawBoost and codec augmentation, and calibrated probabilities. Served with ONNX Runtime INT8.")
    with gr.Tab("Detect"):
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Voice clip")
                chan = gr.Dropdown(list(CHANNELS), value="None (as uploaded)", label="Simulate a transmission channel")
                btn = gr.Button("Analyse", variant="primary")
                gr.Examples(examples, [audio_in, chan], label="ASVspoof eval samples (attack id in file name)")
            with gr.Column():
                label_out = gr.Label(label="Verdict", num_top_classes=2)
                md_out = gr.Markdown()
                heard = gr.Audio(label="Audio the model heard (after channel simulation)", interactive=False)
        plot_out = gr.Plot(label="Explanation")
        btn.click(analyse, [audio_in, chan], [label_out, plot_out, md_out, heard])
    with gr.Tab("Benchmarks"):
        bench_tab()
    with gr.Tab("API"):
        gr.Markdown("""Run the service: `uvicorn api.server:app --port 8000` or `docker build -t voiceguard . && docker run -p 8000:8000 voiceguard`

```bash
curl -F file=@clip.mp3 localhost:8000/v1/detect        # verdict, P(real), per-window scores, saliency
python scripts/stream_client.py clip.wav                 # live scores over WebSocket /v1/stream
curl localhost:8000/metrics                              # Prometheus metrics
```""")

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
