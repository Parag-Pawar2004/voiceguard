# VoiceGuard: voice deepfake detection (speech anti-spoofing)

VoiceGuard decides whether a voice clip is a real human recording or made by a
text-to-speech (TTS) or voice-conversion system. It is an LFCC + Light CNN
(LCNN) model trained and tested on **ASVspoof 2019 Logical Access**, the
standard benchmark for this task, and comes with a Gradio demo.

The project also asks whether the detector is really hearing synthetic speech
or just counting silence. ASVspoof 2019 LA has a known artefact: real and fake
files differ in how much silence they start and end with (Müller et al.,
ASVspoof Workshop 2021). Every model here is also tested on silence-trimmed audio.

![demo](assets/demo_1.png)

## Results (ASVspoof 2019 LA)

The eval set has 71,237 utterances and 13 attacks (A07–A19). Eleven of them do
not appear in training. A16 and A19 reuse the training attacks A04 and A06.
Lower EER (equal error rate) is better.

| System | Eval audio | Dev EER % | **Eval EER %** |
|---|---|---|---|
| LFCC-LCNN (this repo) | raw | 1.26 | **7.48** |
| LFCC-GMM baseline (64 components) | raw | 6.76 | 12.48 |
| LFCC-LCNN, raw-trained | silence trimmed | – | 18.90 |
| LFCC-LCNN, trained on trimmed audio | silence trimmed | 12.49 | 22.47 |
| No model: silence length only | raw | 36.11 | 17.44 |

Findings:

1. **The LCNN beats the classic GMM baseline**: 7.5% vs 12.5% EER on mostly
   unseen attacks. Its worst attack is A17 (18.8% EER), a VAE voice-conversion
   system with waveform filtering. The demo includes an A17 clip that fools the
   model.
2. **Silence is a shortcut.** A "detector" that only measures how much silence
   a file has reaches 17.4% EER on the eval set without looking at the speech
   at all. For A07, A10 and A13 that cue alone gets below 0.5% EER.
3. **Part of the LCNN's accuracy comes from that shortcut.** Testing the same
   model on silence-trimmed audio raises its EER from 7.5% to 18.9%.
4. **Retraining on trimmed audio did not fix it** (22.5% EER). Training loss
   kept falling while dev EER stayed near 12–15%. Once the easy cue is gone,
   the model overfits to the six training attacks. Better options to try next
   are self-supervised front-ends (wav2vec 2.0 / WavLM) and RawBoost-style
   augmentation.

Figures: [error trade-off curve](results/det_curve.png),
[per-attack EER](results/per_attack_eer.png),
[score distributions](results/score_hist.png). Raw numbers are in
`results/summary.csv` and `results/per_attack_eer.csv`. Training curves are in
`results/train_history_*.json`.

**Limits.** One seed per model, 8 epochs on a 2-core CPU, and model selection
on a fixed dev subset (all 2,548 bona fide + 2,500 spoof). Published
LFCC-LCNN results on this benchmark are in a similar range. They use GPU
training and more epochs. min t-DCF is not reported because it needs ASV
scores. The data is 2019-era TTS/VC on VCTK speakers, so newer voice cloners
and phone-quality audio are out of domain.

## How it works

```
waveform (16 kHz) -> 4 s crop / repeat-pad -> LFCC 60 x 401 -> LCNN (174k params) -> score
```

- **Features**: `voiceguard/features.py`. 20 ms Hamming window, 10 ms hop,
  20 linear filters, 20 cepstra + deltas + delta-deltas. This is the
  ASVspoof baseline recipe, written from scratch in PyTorch.
- **Model**: `voiceguard/model.py`. Light CNN with Max-Feature-Map
  activations, per-utterance instance normalisation and average pooling over
  time.
- **Training**: `scripts/train.py`. Each epoch uses all bona fide clips plus a
  fresh 2x random sample of spoofed clips to handle the 1:9 class imbalance.
  Weighted BCE, Adam with a cosine schedule, random 2 s crops.
- **Metric**: `voiceguard/metrics.py`. EER computed by sweeping every score
  as a threshold.
- **Demo**: `app.py`. Scores 4 s windows every 2 s and averages them. The
  threshold is set at the full dev-set EER point.

## Run it

```bash
pip install -r requirements.txt
python app.py                      # demo at http://127.0.0.1:7860 (checkpoints included)
```

To reproduce everything (about 7.5 GB download, about 3 h on a 2-core CPU):

```bash
# ASVspoof 2019 LA parquet shards from the Hugging Face Hub (Bisher/ASVspoof_2019_LA)
mkdir -p ../data_raw && cd ../data_raw
for s in train validation test; do
  curl -L -o $s.parquet https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA/resolve/main/data/$s-00000-of-00001.parquet
done
cd -
python scripts/prepare_data.py --raw-dir ../data_raw   # caches raw + trimmed LFCC (about 11 GB)
./run_all.sh                                            # train both LCNNs, GMM baseline, evaluate
```

## Repo layout

```
voiceguard/   features.py  model.py  metrics.py
scripts/      prepare_data.py  train.py  gmm_baseline.py  evaluate.py
app.py        Gradio demo
checkpoints/  lcnn_raw_s0.pt  lcnn_trimmed_s0.pt
results/      tables, figures, eval scores, training logs
assets/       screenshots, sample eval clips
```

## References

- Wang et al., *ASVspoof 2019: a large-scale public database of synthesized,
  converted and replayed speech*, Computer Speech & Language, 2020.
  The data is released under ODC-By. The sample clips in `assets/examples` come
  from the eval set.
- Lavrentyeva et al., *STC antispoofing systems for the ASVspoof2019
  challenge*, Interspeech 2019 (LCNN).
- Wang & Yamagishi, *A comparative study on recent neural spoofing
  countermeasures for synthetic speech detection*, Interspeech 2021.
- Müller et al., *Speech is silver, silence is golden: what do ASVspoof-trained
  models really learn?*, ASVspoof Workshop 2021.
