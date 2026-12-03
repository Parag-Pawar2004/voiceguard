# Model card: VoiceGuard v2

**Task:** binary classification of 16 kHz speech as bona fide (real human
recording) or spoofed (TTS or voice conversion). The input is scored in 4 s
windows every 2 s.

**Architecture:** frozen WavLM-Base+ truncated to the CNN encoder plus
transformer layers 1–4 (37.7M parameters). The mean of layers 1–4 is pooled 2x
in time and fed to a 2-layer Transformer encoder (d = 128, 4 heads) with
attentive statistics pooling (0.42M trainable parameters). The output is a
One-Class Softmax cosine score, mapped to P(real) by Platt scaling.

**Served artefact:** `models/v2/voiceguard_v2_int8.onnx` (66 MB, dynamic INT8
on MatMul/Gemm) and `config.json` (threshold −0.117 at the dev EER point,
Platt a, b).

**Training data:** ASVspoof 2019 LA train subset: all 2,580 bona fide clips +
2,580 spoofed (430 from each of A01–A06). Each clip has one augmented copy
(RawBoost 50%, MP3/Opus/AAC/GSM codec 30%, coloured noise at 5–30 dB SNR 20%).
Model selection used EER on 2,000 dev clips. Run `attn_aug_ocsoftmax_s0`, the
best of 3 seeds on dev.

**Evaluation (EER, 95% bootstrap CI):**

| Set | n real / fake | EER | ECE |
|---|---|---|---|
| ASVspoof 2019 LA eval (A07–A19) | 1,500 / 1,950 | 0.93% (0.6–1.3) | 0.013 |
| eval, MP3 32 kbps | 500 / 500 | 1.4% (0.4–2.6) | 0.012 |
| eval, Opus 16 kbps | 500 / 500 | 1.0% (0.4–1.8) | 0.011 |
| eval, GSM phone | 500 / 500 | 2.6% (1.4–3.8) | 0.022 |
| eval, 10 dB noise | 500 / 500 | 1.6% (0.8–2.4) | 0.016 |
| eval, silence trimmed | 500 / 500 | 26.8% (24.2–29.6) | 0.399 |
| In-the-Wild (public figures) | 2,400 / 2,400 | 18.5% (17.5–19.8) | 0.183 |

**Known failure modes:**

- Accuracy falls sharply when leading and trailing silence is removed. The
  model has partly learned a dataset artefact.
- On real-world audio it is biased towards calling genuine speech fake.
- Attack A18 is its weakest ASVspoof attack (9.3% EER).
- INT8 adds about 1.3 points of EER out of domain.

**Intended use:** research, education and a screening signal, used alongside
other evidence. Not intended for legal or forensic decisions, or for
automatically penalising people.

**Ethical note:** a false "fake" verdict on a real person's voice can do harm.
Show the calibrated probability and the In-the-Wild caveat, as the demo does.

**Data licences:** ASVspoof 2019 is ODC-By; In-the-Wild is Apache-2.0;
WavLM-Base+ is MIT.
