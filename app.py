"""VoiceGuard local app (Gradio): upload or record a clip, get a calibrated verdict.

Run:  python app.py  ->  http://127.0.0.1:7860
Uses the newest exported ONNX INT8 model (models/v3).
"""
from __future__ import annotations

import time

import gradio as gr
import matplotlib
import numpy as np
from scipy.signal import resample_poly

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from voiceguard.audio import SR  # noqa: E402
from voiceguard.inference import VoiceGuardV2  # noqa: E402

MODEL = VoiceGuardV2.onnx(int8=True)
BG, PANEL, INK, MUTED, CYAN, REAL, FAKE = "#0b0f17", "#121a28", "#e6edf7", "#6f7f96", "#22d3ee", "#34d399", "#f87171"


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


def analyse(audio, mode="balanced"):
    if audio is None:
        raise gr.Error("Upload or record a voice clip first.")
    wav = to_mono_16k(*audio)[:60 * SR]
    if len(wav) < SR // 2:
        raise gr.Error("Please use at least 1 second of speech.")
    t0 = time.perf_counter()
    r = MODEL(wav, mode=mode.lower())
    ms = 1000 * (time.perf_counter() - t0)
    real = r.verdict == "real"
    conf = abs(r.p_real - 0.5) * 2
    md = (f"## {'Likely authentic' if real else 'Likely AI-generated'}\n"
          f"**{100 * r.p_real:.0f}% authentic** · confidence {'high' if conf > .8 else 'medium' if conf > .4 else 'low'} · "
          f"{len(wav) / SR:.1f} s analysed in {ms:.0f} ms on CPU\n\n"
          "<span style='color:#6f7f96'>Results are probabilistic and should be weighed alongside other evidence.</span>")
    return {"Authentic": r.p_real, "AI-generated": 1 - r.p_real}, plot(wav, r), md


def plot(wav, r):
    fig, ax = plt.subplots(figsize=(9, 2.6), facecolor=PANEL)
    ax.set_facecolor(PANEL)
    t = np.arange(len(wav)) / SR
    peak = np.abs(wav).max() + 1e-9
    ax.imshow(r.saliency[None, :len(r.saliency_t)], aspect="auto", cmap="Purples", alpha=0.65,
              extent=[0, r.saliency_t[-1] + 0.04, -1.1, 1.1], vmin=0, vmax=1.4)
    ax.plot(t, wav / peak, lw=0.4, color=CYAN)
    for w in r.windows:
        ax.hlines(-1.25, w["start"], w["end"], color=REAL if w["p_real"] >= 0.5 else FAKE, lw=5)
    ax.set_ylim(-1.4, 1.15)
    ax.set_yticks([])
    ax.set_xlabel("seconds", color=MUTED)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where the model looked (violet = attention, bar = per-segment verdict)", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    return fig


theme = gr.themes.Base(primary_hue="cyan", neutral_hue="slate").set(
    body_background_fill=BG, body_background_fill_dark=BG, block_background_fill=PANEL, block_background_fill_dark=PANEL,
    body_text_color=INK, body_text_color_dark=INK, block_border_color="#223047", block_border_color_dark="#223047")

with gr.Blocks(title="VoiceGuard: AI voice deepfake detection") as demo:
    gr.Markdown("# VoiceGuard\nDetect AI-generated and cloned voices. Upload a file or record from your microphone.")
    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Voice clip")
            mode_in = gr.Radio(["Balanced", "Strict", "Paranoid"], value="Balanced", label="Sensitivity",
                               info="Stricter modes catch more fakes but flag more real voices (~3% / ~8%).")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column():
            label_out = gr.Label(label="Verdict", num_top_classes=2)
            md_out = gr.Markdown()
    plot_out = gr.Plot(label="Explanation")
    btn.click(analyse, [audio_in, mode_in], [label_out, plot_out, md_out])

if __name__ == "__main__":
    demo.launch(theme=theme)
