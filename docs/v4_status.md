# VoiceGuard v4: status (31 December 2026)

**Active development.** The released model and live demo are v3 (`main`). This branch holds v4 work in progress.

## What v4 is
- Large model (trained): W2V-BERT 2.0, 16 layers, multi-head attentive pooling and a 20 ms frame head, 389.8 M parameters, 397,572 training clips.
- Small model (not trained yet): WavLM-Base+, 8 layers, 68.7 M parameters, to be distilled from the large one.

## Interim results, large v4 model
| Test set | Clips | EER | 95% interval |
|---|---|---|---|
| In-the-Wild (never used in v4 training) | 31,779 | 1.25% | 1.11 to 1.42 |
| ASVspoof 2021 DF | 611,829 | 1.25% | 1.19 to 1.33 |

These are interim. Read them with the two points below. Full metrics: `results/v4_interim/`.

## Known issues
- **Training label bug.** 3,729 real VCTK recordings from DFADD were labelled fake, and 3,627 of them were used to train the large model. The data script is fixed; the model has not been retrained. The effect is not measured.
- **Overlap audit** (audio fingerprints, sampled clips): no match in 6,400 In-the-Wild clips; 7 of 3,000 for ASVspoof 2021 DF, which is also partly derived from 2019 evaluation audio. Larger overlap for DECRO, CFAD and ASVspoof 2019 LA.
- 2021 DF: at the fixed threshold, 8.2% of real clips are flagged as fake.

## Not done yet
Remaining benchmarks, new-generator test set, small model, speed and latency, stress tests, agent benchmark. `notebooks/voiceguard_v4_final.ipynb` runs them; its scoring, speed and agent steps have not been run yet.

## Code on this branch
`voiceguard/engine.py`, `agent.py`, `mcp_server.py`, `cli.py`; `api/server_v4.py`, `web/v4.html`, `extension/` (not tested in a browser; they need v4 model files that are not published yet); `training/`.
