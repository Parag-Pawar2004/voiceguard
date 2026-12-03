# Model card: VoiceGuard v3

**Task.** Binary classification of 16 kHz speech as bona fide (a real human
recording) or spoofed (text-to-speech or voice conversion). Audio is scored
in 4 s windows every 2 s, and the window scores are averaged.

**Architecture.**
- Frozen WavLM-Base+, truncated to the CNN encoder plus transformer layers
  1–8.
- Two branches:
  - Attention branch: mean of layers 1–4, pooled 2x in time, fed to a
    2-layer Transformer (d = 128) with attentive statistics pooling.
  - Middle-layer branch: mean and standard deviation of layers 5–8 over
    time, combined with learned layer weights and fed to an MLP.
- The two embeddings are concatenated and mapped to one logit.
- Three seed heads share the encoder, and their logits are averaged.
- Platt scaling turns the averaged logit into P(real).

**Served artefact.** `models/v3/voiceguard_v3_int8.onnx` (97 MB, dynamic INT8
on MatMul/Gemm) and `config.json` (threshold −2.916 at the EER point of the
combined dev set; Platt a = 1.149, b = 2.871).

**Training data.**
- ASVspoof 2019 LA train subset: 2,580 bona fide + 2,580 spoofed clips
  (attacks A01–A06).
- One augmented copy of each clip (RawBoost, codec or noise).
- One copy with leading and trailing silence removed.
- In-the-Wild clips of 24 public figures (4,295 clips, oversampled 2x).

Model selection used EER on ASVspoof dev (2,000 clips) and on 8 further
In-the-Wild speakers (1,827 clips).

**Evaluation (EER, 95% bootstrap CI).**

| Set | n real / fake | EER | Accuracy at threshold | ECE |
|---|---|---|---|---|
| In-the-Wild, 22 unseen speakers | 894 / 929 | 1.59% (1.1–2.2) | 98.4% | 0.012 |
| ASVspoof 2019 LA eval (A07–A19) | 1,500 / 1,950 | 2.26% (1.7–2.7) | 86.8% | 0.135 |
| eval, MP3 32 kbps | 500 / 500 | 1.6% | 91.2% | 0.091 |
| eval, Opus 16 kbps | 500 / 500 | 2.2% | 92.0% | 0.081 |
| eval, GSM phone | 500 / 500 | 3.0% | 89.2% | 0.107 |
| eval, 10 dB noise | 500 / 500 | 4.6% | 87.1% | 0.127 |
| eval, silence removed | 500 / 500 | 6.4% | 85.7% | 0.135 |

**Known failure modes.**
- **Studio TTS slips through at the deployed threshold.** On clean studio
  audio, unseen attacks score higher than on real-world audio, and 23% of
  ASVspoof eval spoofs pass as real. The strict and paranoid modes (thresholds
  0.853 and 3.195, chosen on dev to flag ~3% / ~8% of real dev clips) cut this
  to 12.1% / 7.6%, at 3.8% / 9.7% real In-the-Wild clips flagged.
  A10 is the weakest attack (6% EER, still 78% accepted in paranoid mode).
- **Calibration holds only on real-world audio.** It is reliable on
  In-the-Wild but not on ASVspoof.
- **Modern voice cloners are out of domain.** Zero-shot cloners released
  after the training data were not tested.

**Intended use.** A screening signal for research, education and
trust-and-safety triage, used alongside other evidence. Not for legal or
forensic decisions, or for automatically penalising people.

**Ethics.** A false "fake" verdict on a real person's voice can do harm.
Show the probability and the limitations; the app states that results are
probabilistic.

**Licences.** ASVspoof 2019: ODC-By. In-the-Wild: Apache-2.0. WavLM-Base+:
MIT.
