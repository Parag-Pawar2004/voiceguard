# VoiceGuard: AI voice-deepfake detection that holds up on real-world audio

[![Live app](https://img.shields.io/badge/live%20app-runs%20in%20your%20browser-22d3ee)](https://parag-pawar2004.github.io/voiceguard/)
[![ci](https://github.com/Parag-Pawar2004/voiceguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Parag-Pawar2004/voiceguard/actions/workflows/ci.yml)
[![pages](https://github.com/Parag-Pawar2004/voiceguard/actions/workflows/pages.yml/badge.svg)](https://github.com/Parag-Pawar2004/voiceguard/actions/workflows/pages.yml)

> **Active development: VoiceGuard v4.** A larger model and a wider evaluation are in progress on the
> [`v4` branch](https://github.com/Parag-Pawar2004/voiceguard/tree/v4). Interim results, known issues and what
> is left are in its [status page](https://github.com/Parag-Pawar2004/voiceguard/blob/v4/docs/v4_status.md).
> The live app and the results below are v3.

**Try it: https://parag-pawar2004.github.io/voiceguard/**. Upload or record a voice
clip. The INT8 model runs entirely in your browser (ONNX Runtime Web, multi-threaded
WebAssembly), so no audio is uploaded.

VoiceGuard tells real human speech apart from text-to-speech and voice-cloned
speech. The current model (v3) combines two WavLM views of the audio:

- an attention branch over early layers (1–4)
- a statistics branch over middle layers (5–8)

It is trained on ASVspoof 2019 plus real deepfakes of public figures, with
silence-removal, codec and RawBoost augmentation. It is served as a 97 MB INT8
ONNX ensemble from a FastAPI service, a Docker image and a static web app.

![VoiceGuard web app](assets/web_v3.png)

## Results

Equal error rate (EER), lower is better, 95% bootstrap confidence intervals.
All three versions were scored on **the same clips**.

| Test set | v1 LFCC-LCNN | v2 WavLM + attention | **v3 (deployed)** |
|---|---|---|---|
| **In-the-Wild, 22 public figures never seen in training** (1,823 clips) | 74.6% | 14.0% (12.3–15.7) | **1.6%** (1.1–2.2) |
| ASVspoof 2019 LA eval, 11 unseen attacks (3,450 clips) | 7.7% | **0.9%** (0.6–1.3) | 2.3% (1.7–2.7) |
| eval through MP3 32 kbps | 71.2% | 1.4% | 1.6% |
| eval through Opus 16 kbps | 31.2% | 1.0% | 2.2% |
| eval through GSM phone codec | 16.8% | 2.6% | 3.0% |
| eval with 10 dB background noise | 45.0% | 1.6% | 4.6% |
| eval with leading/trailing silence removed | 20.2% | 26.8% | **6.4%** (5.0–8.4) |
| **Worst case across the 7 test sets** | 74.6% | 26.8% | **6.4%** |
| **Mean across the 7 test sets** | 38.1% | 6.9% | **3.1%** |
| **Pooled ASVspoof + In-the-Wild, one global threshold** | – | 7.1% | **4.4%** |
| Accuracy at the deployed threshold, In-the-Wild | – | 78.6% | **98.4%** |

![robustness](results/v3/robustness_heatmap.png)

### What changed in v3, and what each change bought (ablation, mean of seeds)

| Configuration | In-the-Wild | ASVspoof eval | silence removed |
|---|---|---|---|
| v2: early-layer attention, ASVspoof only | 14.0% | 0.9% | 26.8% |
| dual-branch, ASVspoof + silence-trim aug, **no** real-world data | 10.4 ± 1.4% | 5.4 ± 2.6% | 8.1 ± 1.3% |
| attention only + real-world data | 1.8 ± 1.1% | 3.8 ± 0.2% | 7.6 ± 0.3% |
| **dual-branch + real-world data (v3, 3 seeds)** | **1.9 ± 0.5%** | **2.7 ± 0.6%** | 8.1 ± 0.6% |
| v3 as deployed: 3-seed ensemble | **1.6%** | **2.3%** | **6.4%** |

1. **Real-world training data is the biggest win.** Training on In-the-Wild
   clips of 24 public figures takes EER on 22 *other* public figures from 10.4%
   to about 1.9%. The split is by speaker: no test speaker's voice, real or
   fake, is used for training or model selection.
2. **Silence-removal augmentation removes the shortcut.** v1 and v2 partly
   detected fakes by how much silence a file had. With trimmed copies in
   training, the error on silence-removed audio falls from 26.8% to 6.4%.
3. **The middle-layer branch helps on ASVspoof and noise.** Earlier layer
   probing showed real-world evidence peaks in WavLM layers 5–6, so v3 adds
   pooled statistics from layers 5–8. Compared with attention only, the
   ensemble improves ASVspoof eval (3.4% → 2.3%) and noise (7.6% → 4.6%).
4. **Seed ensembling** (mean logit of 3 heads sharing one WavLM) lowers every
   number again at almost no inference cost.

The deployed configuration (dual-branch, full data, 3-seed ensemble) was
fixed before any test set was scored. Model selection used only the dev
sets: ASVspoof dev plus 8 separate In-the-Wild speakers.

### Known limits

- **Trade-off on lab benchmarks.** v3 is slightly worse than v2 on ASVspoof
  eval (2.3% vs 0.9%) and in noise. Part of v2's lead came from the silence
  shortcut, which v3 no longer uses.
- **One threshold does not fit studio TTS.** Scores on clean studio audio sit
  higher than on real-world audio. At the default threshold, set on the
  combined dev set, 23% of unseen ASVspoof attacks are accepted as real, while
  In-the-Wild errors stay balanced (1.6% / 1.6%). Stricter
  [sensitivity modes](#sensitivity-modes) cut this to 12% or 8%.
- **A10 is the real gap.** Tacotron 2 + WaveRNN fakes (A10) are accepted 99%
  of the time at the default threshold and 78% even in paranoid mode, although
  their EER is only 6%: they score like real speech, not just slightly above
  the threshold. See `results/v3/per_attack.csv`.
- **In-the-Wild test is speaker-disjoint, not source-disjoint.** Test clips
  come from the same collection as the training clips. Modern zero-shot
  voice cloners (2024 and later) remain out of domain.
- **CPU-only training.** WavLM is frozen, data are stratified subsets, and
  the ensemble has 3 seeds.
- **Not a forensic tool.** Use the output as one signal among others.

### Sensitivity modes

The default threshold balances errors on the dev set. Two stricter thresholds
are also chosen on dev data only, by the share of real dev clips each may flag
(`scripts/v3_operating_points.py`). Test results:

| Mode | Lab fakes accepted (ASVspoof eval) | Real voices flagged (unseen In-the-Wild speakers) |
|---|---|---|
| Balanced (default) | 23.3% | 1.6% |
| Strict | 12.1% | 3.8% |
| Paranoid | 7.6% | 9.7% |

Pick a mode in the web app, with `?mode=strict` on the API, or
`model(wav, mode="strict")` in Python.

### Deployment

| Runtime (600 + 600 parity clips, batch 1, 2 CPU threads) | ASVspoof EER | In-the-Wild EER | Median latency per 4 s | Size |
|---|---|---|---|---|
| PyTorch, WavLM truncated to 8 layers | 1.67% | 1.33% | 274 ms | – |
| ONNX Runtime FP32 | 1.67% | 1.33% | 266 ms | 276 MB |
| **ONNX Runtime INT8 (served)** | 1.33% | 1.33% | **196 ms (20x real time)** | **97 MB** |

- The exported graph matches the evaluation pipeline to within 0.0014 in
  score.
- INT8 scores correlate 0.998 or better with FP32.
- WavLM layers 9–12 are cut, since nothing reads them.

## How it works

```
audio -> 16 kHz mono -> 4 s windows (2 s hop)
      -> WavLM-Base+ (frozen, CNN + transformer layers 1-8)
           |-- mean of layers 1-4 -> 2x time pooling -> 2-layer Transformer + attentive pooling -> 128-d
           `-- mean/std of layers 5-8 -> learned layer weights -> MLP --------------------------> 128-d
      -> concat -> logit, x3 seed heads (mean) -> Platt scaling -> P(real)
```

- **Augmentation:** RawBoost (convolutive, impulsive and coloured noise);
  MP3, Opus, AAC and GSM codecs through ffmpeg; coloured noise; and
  leading/trailing silence removal.
- **Explainability:** the attention weights show which moments drove each
  decision. The app draws them over the waveform.
- **Engineering:** an MLflow-tracked 3-seed grid, stratified bootstrap
  confidence intervals, a torch-free FastAPI server (REST + WebSocket
  streaming + Prometheus metrics), Docker, GitHub Actions CI with a Docker
  smoke test, and a static GitHub Pages build.

## Run it

```bash
pip install -r requirements.txt
python app.py                                    # local UI on :7860
uvicorn api.server:app --port 8000               # REST + streaming API
curl -F file=@clip.mp3 localhost:8000/v1/detect  # -> {"p_real": ..., "verdict": ..., "windows": [...], ...}
curl -F file=@clip.mp3 "localhost:8000/v1/detect?mode=strict"   # balanced | strict | paranoid
python scripts/stream_client.py clip.wav         # live verdict every second over WebSocket
docker build -t voiceguard . && docker run -p 8000:8000 voiceguard
pytest -q                                        # 24 tests
```

## Reproduce

```bash
# data: ASVspoof 2019 LA (Bisher/ASVspoof_2019_LA) -> ../data_raw ; In-the-Wild shards 0 and 4
#       (SpeechAntiSpoofingBenchmarks/InTheWild) -> ../data_itw
python scripts/prepare_data.py --raw-dir ../data_raw && ./run_all.sh           # v1 (LFCC-LCNN)
python scripts/v2_manifest.py && python scripts/v2_extract.py --sets train dev eval itw train_aug \
    eval_trimmed eval_mp3_32k eval_opus_16k eval_gsm_phone eval_noise_10dB --seq-layers 1 2 3 4
./scripts/v2_run_grid.sh                                                       # v2 grid + export
python scripts/v3_manifest.py                                                  # speaker split + new sets
python scripts/v2_extract.py --sets itw_rest train_trim --seq-layers 1 2 3 4
./scripts/v3_run.sh && python scripts/v3_export.py                             # v3 train, evaluate, export
python scripts/v3_operating_points.py                                          # per-attack table, sensitivity modes
```

## Repo layout

```
voiceguard/   audio.py  features.py  augment.py  ssl_models.py (DualBranch, attention, OC-Softmax)
              torch_pipeline.py (exported graphs)  inference.py (ONNX/PyTorch runtime)  metrics.py  model.py (v1)
scripts/      v3_manifest  v3_train  v3_evaluate  v3_operating_points  v3_export  build_site  (+ v2 and v1 scripts)
api/          server.py          web/   index.html (the live app)          app.py   local Gradio UI
models/v3/    config.json  voiceguard_v3_int8.onnx  head_{0,1,2}.pt
results/v3/   comparison, grid, ensembles, per-attack, operating-point tables and figures      MODEL_CARD.md
docs/         v1_README.md  v2_README.md (earlier versions, including the layer-probing study)
```

## Roadmap

- [x] Per-attack error breakdown and dev-derived sensitivity modes
- [ ] **A10 hard-negative mining.** Add Tacotron-style neural-vocoder fakes
      (from a public TTS model, never ASVspoof eval) to training and check
      that A10 acceptance drops without hurting In-the-Wild.
- [ ] **Source-disjoint test.** Evaluate on a second real-world collection
      (e.g. MLAAD or ASVspoof 5) so the test does not share a source with training.
- [ ] **Modern zero-shot cloners.** Build a small test set from 2024+ open
      voice-cloning models and report EER on it.
- [ ] **Fine-tune the top WavLM layers** (LoRA) on a GPU instead of keeping the
      encoder frozen.
- [ ] **Smaller browser model.** Distil the 3-head ensemble into one head and
      try 4-bit weights to get the web download under 50 MB.
- [ ] **Segment-level output.** Return a fake/real timeline for long or
      partly-edited recordings, not just one verdict.

## References

- Chen et al., *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*, IEEE JSTSP 2022.
- Müller et al., *Does Audio Deepfake Detection Generalize?*, Interspeech 2022 (In-the-Wild dataset, Apache-2.0).
- Müller et al., *Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?*, ASVspoof Workshop 2021.
- Tak et al., *RawBoost: A Raw Data Boosting and Augmentation Method applied to Automatic Speaker Verification Anti-Spoofing*, ICASSP 2022.
- Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech*, Computer Speech & Language 2020 (ODC-By).
- Yang et al., *SUPERB: Speech processing Universal PERformance Benchmark*, Interspeech 2021.
