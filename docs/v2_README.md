# VoiceGuard v2: robust voice-deepfake detection with self-supervised speech models

[![Live demo](https://img.shields.io/badge/live%20demo-runs%20in%20your%20browser-8a3a18)](https://parag-pawar2004.github.io/voiceguard/)
[![ci](https://github.com/Parag-Pawar2004/voiceguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Parag-Pawar2004/voiceguard/actions/workflows/ci.yml)
[![pages](https://github.com/Parag-Pawar2004/voiceguard/actions/workflows/pages.yml/badge.svg)](https://github.com/Parag-Pawar2004/voiceguard/actions/workflows/pages.yml)

**Try it: https://parag-pawar2004.github.io/voiceguard/** The INT8 model runs
fully in your browser with ONNX Runtime Web (WebAssembly), so no server is
involved and your audio never leaves your device.

VoiceGuard detects AI-generated speech (text-to-speech and voice conversion).
v2 replaces the v1 hand-crafted LFCC + CNN detector with a frozen **WavLM**
self-supervised encoder and an attention back-end. It is trained with
**RawBoost and codec augmentation** and tested beyond the usual benchmark: under
phone, MP3, Opus and noise channels, with silence removed, and on
**In-the-Wild**, a set of real deepfakes of public figures.

The model is cut to the 4 WavLM layers it needs, exported to **ONNX**,
**INT8-quantised**, and served with **FastAPI** (REST + WebSocket streaming +
Prometheus metrics) in a **Docker** image that has no PyTorch.

| | v1 (LFCC-LCNN) | **v2 (deployed)** |
|---|---|---|
| ASVspoof 2019 LA eval, 11 unseen attacks (EER) | 7.65% | **0.93%** (95% CI 0.6–1.3) |
| eval through MP3 32 kbps | 71.2% | **1.4%** |
| eval through GSM phone codec | 16.8% | **2.6%** |
| eval with 10 dB background noise | 45.0% | **1.6%** |
| In-the-Wild real-world deepfakes | 80.5% | **18.5%** (17.5–19.8) |
| CPU latency per 4 s of audio (2 cores) | – | **131 ms** (30x real time), 66 MB model |

![demo](../assets/v2_demo_fake_phone.png)

## What is in the project

| Area | What was built |
|---|---|
| Self-supervised front-end | Frozen WavLM-Base+ (94M parameters); all 13 hidden layers cached for 27,170 clips |
| Interpretability | Linear probe on every layer, to find where deepfake evidence lives (in-domain vs real-world) |
| Back-ends | SUPERB-style learnable layer weighting + MLP; Transformer encoder + attentive statistics pooling |
| Loss functions | Binary cross-entropy vs One-Class Softmax (Zhang et al. 2021), the loss proposed for unseen attacks |
| Augmentation | RawBoost (linear/non-linear convolutive, impulsive and coloured noise), ffmpeg MP3/Opus/AAC/GSM codecs with encoder-delay alignment, SNR-controlled noise |
| Evaluation | 10 SSL configurations x 3 seeds (30 runs) + v1 baseline; stratified bootstrap 95% CIs; robustness matrix over 7 conditions; per-attack EER; out-of-domain test |
| Calibration | Platt scaling on dev; ECE, Brier and a reliability diagram |
| Compression | Probe-guided layer truncation (bit-identical, 1.8x faster); ONNX export; dynamic INT8 quantisation with an accuracy-parity check |
| Serving | FastAPI `/v1/detect` (any audio format via ffmpeg), WebSocket `/v1/stream` live scoring, `/metrics`, health check |
| MLOps | MLflow tracking (SQLite), pytest (21 tests incl. API and streaming), GitHub Actions CI with Docker smoke test, PyTorch-free serving image |
| Web demo | Static GitHub Pages site: the same INT8 ONNX model on ONNX Runtime Web (WebAssembly), upload or microphone input, attention explanation. Scores match the Python server to three decimals |
| UI | Gradio app: channel simulation, attention-based explanation, calibrated P(real), v1-vs-v2 comparison, benchmark dashboard |

## Results

All numbers are EER (%). Lower is better; 50% is chance. Seed-averaged
numbers are means over 3 seeds. The deployed row uses its best-dev seed.

### 1. Robustness matrix

The ASVspoof columns use the same 1,000 eval clips in every condition, so they
compare like with like. In-the-Wild has 4,800 clips (2,400 real and 2,400 fake).

![robustness](../results/v2/robustness_heatmap.png)

- **Self-supervised features fix v1's channel fragility.** MP3 compression
  takes v1 from 7% to 71% EER, so it fails completely. The WavLM models stay
  at 1–3%. GSM phone audio: 16.8% → 1.9–2.8% for the attention models.
- **Augmentation is what handles noise.** At 10 dB SNR, the attention model
  goes from 5.7% to 1.7% once trained with RawBoost and codecs.
- **v1 fails entirely on real-world deepfakes.** Its In-the-Wild EER is 80%,
  which means its scores point the wrong way. Most WavLM models reach 14–22%.
- **The silence shortcut survives the switch to SSL.** With leading and
  trailing silence removed, every model degrades: 10–30% vs about 1% clean. v1
  found this shortcut in ASVspoof 2019 LA (Müller et al., 2021). v2 shows
  self-supervised features still use it.

### 2. Configuration grid (3 seeds each)

| Config | ASVspoof eval | In-the-Wild | silence trimmed | noise 10 dB |
|---|---|---|---|---|
| attention, clean, BCE | 0.69 ± 0.15 | **14.06 ± 0.67** | **10.2 ± 0.6** | 5.67 ± 0.99 |
| attention, clean, OC-Softmax | **0.67 ± 0.12** | 16.08 ± 0.95 | 13.33 ± 4.23 | 5.93 ± 0.64 |
| attention, aug, BCE | 0.84 ± 0.05 | 17.44 ± 1.37 | 13.07 ± 1.97 | **1.67 ± 0.31** |
| **attention, aug, OC-Softmax (deployed)** | 1.22 ± 0.45 | 17.61 ± 0.88 | 23.13 ± 5.35 | 2.13 ± 0.61 |
| weighted layers, clean, BCE | 2.04 ± 0.17 | 19.01 ± 0.67 | 16.47 ± 1.45 | 11.2 ± 0.0 |
| weighted layers, aug, BCE | 1.62 ± 0.05 | 18.99 ± 0.80 | 20.0 ± 1.11 | 5.0 ± 0.69 |
| v1 LFCC-LCNN | 7.65 | 80.46 | 20.2 | 45.0 |

Full grid (all 11 systems, 8 test sets) is in `results/v2/grid.csv`.

The deployed configuration was fixed before any test result was seen. That
pre-registration is why it is deployed even though it is not the best row.
What the grid shows instead:

- **OC-Softmax did not beat plain BCE here.** It made results less stable
  across seeds (silence-trimmed: ±5.4 vs ±0.6) and slightly worse on
  In-the-Wild.
- **Augmentation is a trade-off, not a free win.** It fixes noise but costs
  about 3 points on In-the-Wild. The deepfakes there are mostly clean studio
  audio, so channel robustness does not help.
- **Recommendation for v3:** attention + BCE, augmentation tuned towards milder
  degradations.

### 3. Where in WavLM is deepfake evidence? (layer probing)

![probe](../results/v2/layer_probe.png)

A logistic-regression probe was trained on each layer's pooled output.

- On ASVspoof, evidence peaks in **layers 1–3** (0.3% dev EER at layer 1).
  Layer 12 is the worst, so the last layer is the wrong one to use.
- On **real-world** deepfakes the best layers are **5–6** (14.2% vs 25.7% at
  layer 1).
- So the layers that look best in-domain are not the ones that transfer. The
  deployed model reads layers 1–4, which were chosen on an in-domain pilot
  probe before this was known. That choice probably costs real-world accuracy
  and is the first thing to change in v3.

### 4. Per-attack EER (ASVspoof eval)

![per attack](../results/v2/per_attack.png)

v2 is below 1% on 12 of 13 attacks, including A17, which fooled v1 (18% →
0.67%). Its one weak spot is **A18 (9.3%)**, an attack v1 handles well (0.7%).
The two models make different mistakes, so fusing them by logistic regression
on dev lowers ASVspoof eval EER to **0.52%**. Fusion is not used in deployment:
it worsens In-the-Wild (35%) and noise (23%), where v1 collapses.

### 5. Calibration

![calibration](../results/v2/reliability.png)

Platt scaling on dev makes the probabilities reliable in-domain: ECE 0.013 on
ASVspoof eval. On In-the-Wild, ECE is 0.18. The model is **overconfident that
genuine celebrity speech is fake**: of clips given P(real) ≈ 0.25, about 80% are
real. At the dev threshold, accuracy is 97.8% on ASVspoof eval and 82.3% on
In-the-Wild. The demo prints this caveat.

### 6. Deployment: compression without losing accuracy

Measured on 600 raw ASVspoof eval clips (300 real, 300 fake), batch 1, 2 CPU
threads:

| Runtime | EER | Score r vs reference | Median / p95 latency | Speed | Size |
|---|---|---|---|---|---|
| PyTorch, full WavLM (12 layers) | 1.00% | 1 (reference) | 276 / 335 ms | 14.5x real time | 378 MB |
| PyTorch, truncated to 4 layers | 1.00% | 1.000 (bit-identical) | 154 / 169 ms | 26x | 152 MB |
| ONNX Runtime FP32 | 1.00% | 1.000 | 152 / 177 ms | 26x | 154 MB |
| **ONNX Runtime INT8 (served)** | 0.67% | 0.998 | **131 / 174 ms** | **30.5x** | **66 MB** |

Truncation is exact because the back-end only reads layers 1–4. Layers 5–12
are dead weight at inference. INT8 is 5.7x smaller and 2.1x faster than full
PyTorch with no in-domain loss. On a 600-clip In-the-Wild sample it costs
1.3 points of EER (20.3% → 21.7%, `results/v2/int8_itw_parity.json`).

## Run it

```bash
pip install -r requirements.txt
python app.py                                   # Gradio UI on :7860

uvicorn api.server:app --port 8000              # REST + streaming API
curl -F file=@clip.mp3 localhost:8000/v1/detect
python scripts/stream_client.py clip.wav        # live P(real) every second over WebSocket

docker build -t voiceguard . && docker run -p 8000:8000 voiceguard   # PyTorch-free image
pytest -q                                       # 21 tests
```

`/v1/detect` returns JSON:

```json
{"p_real": 0.0013, "verdict": "fake", "score": -0.364, "threshold": -0.117,
 "windows": [{"start": 0.0, "end": 3.45, "p_real": 0.0013}],
 "saliency": {"t": [...], "w": [...]}, "latency_ms": 132.8, "runtime": "onnxruntime-int8"}
```

## Reproduce

```bash
# data: ASVspoof 2019 LA (Bisher/ASVspoof_2019_LA) -> ../data_raw, In-the-Wild shards 0 and 4
#       (SpeechAntiSpoofingBenchmarks/InTheWild) -> ../data_itw
python scripts/prepare_data.py --raw-dir ../data_raw     # v1 LFCC features + metadata
./run_all.sh                                             # v1 LCNN (needed for comparison)
python scripts/v2_manifest.py                            # 27,170-clip stratified manifest
python scripts/v2_extract.py --sets pilot pilot_dev && python scripts/v2_probe.py   # pilot layer choice
python scripts/v2_extract.py --sets train dev eval itw train_aug eval_trimmed eval_mp3_32k \
       eval_opus_16k eval_gsm_phone eval_noise_10dB --seq-layers 1 2 3 4            # about 3 h on 2 CPU cores
python scripts/v2_probe.py --train train --test dev eval itw --plot
./scripts/v2_run_grid.sh                                 # 30 runs, then evaluate + export
mlflow ui --backend-store-uri sqlite:///mlflow.db        # browse runs
```

## Limits

- **Subsets, not full test sets.** The ASVspoof eval subset has 3,450 clips
  (1,500 real + 150 per attack) and In-the-Wild has 4,800 of 31,779 clips.
  These sizes were set by CPU time. The confidence intervals show the
  resulting uncertainty.
- **Frozen encoder.** WavLM was not fine-tuned. Published fine-tuned SSL
  systems (e.g. XLS-R + AASIST) report lower In-the-Wild EERs, but they need a
  GPU.
- **Training data.** ASVspoof 2019 only: 2019-era attacks on VCTK speakers.
  Modern zero-shot voice cloners are out of domain, and the In-the-Wild
  results show the gap.
- **RawBoost is simplified.** The linear/non-linear convolutive branch does not
  attenuate the higher-order terms the way the paper does, so it distorts more
  harshly. This is documented in `voiceguard/augment.py` and kept as-is so the
  trained models can be reproduced.
- **Not a forensic tool.** Use the output as one signal among several.

## Repo layout

```
voiceguard/  audio.py (numpy-only)  features.py (LFCC)  augment.py (RawBoost, codecs)
             ssl_models.py (back-ends, OC-Softmax)  torch_pipeline.py  inference.py (ONNX/PyTorch runtime)
             model.py (v1 LCNN)  metrics.py (EER)
scripts/     v2_manifest  v2_extract  v2_probe  v2_train  v2_evaluate  v2_export  stream_client  (+ v1 scripts)
api/         server.py (FastAPI)
web/         index.html (in-browser demo; built by scripts/build_site.py, deployed by .github/workflows/pages.yml)
app.py       Gradio UI          Dockerfile  requirements-serve.txt  .github/workflows/ci.yml
models/v2/   config.json  backend.pt  voiceguard_v2_int8.onnx
results/v2/  grid, robustness, per-attack, probe, deployment tables, figures
MODEL_CARD.md  tests/
```

## References

- Chen et al., *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*, IEEE JSTSP 2022.
- Tak et al., *RawBoost: A Raw Data Boosting and Augmentation Method applied to Automatic Speaker Verification Anti-Spoofing*, ICASSP 2022.
- Zhang, Jiang & Duan, *One-Class Learning Towards Synthetic Voice Spoofing Detection*, IEEE Signal Processing Letters 2021.
- Müller et al., *Does Audio Deepfake Detection Generalize?*, Interspeech 2022 (In-the-Wild dataset, Apache-2.0).
- Müller et al., *Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?*, ASVspoof Workshop 2021.
- Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech*, Computer Speech & Language 2020 (ODC-By).
- Yang et al., *SUPERB: Speech processing Universal PERformance Benchmark*, Interspeech 2021 (weighted-layer probing).
- v1 write-up (LFCC-LCNN, silence-shortcut analysis): `v1_README.md`.
