"""Build the v2 evaluation manifest: stratified subsets that fit a CPU budget.

Sets (label 1 = bona fide, 0 = spoof):
  pilot       400 + 400 train clips, for choosing WavLM layers (probe)
  pilot_dev   400 + 400 dev clips
  train       all 2,580 bona fide + 2,580 spoof (430 per attack A01-A06)
  train_aug   the same 5,160 clips, each with one random degradation
  dev         1,000 + 1,000 (attacks A01-A06)
  eval        1,500 bona fide + 150 per attack A07-A19 (1,950 spoof)
  eval_<cond> 500 + 500 of those eval clips under mp3_32k, opus_16k, gsm_phone,
              noise_10dB and trimmed (leading/trailing silence removed)
  itw         In-the-Wild: 2,400 bona fide + 2,400 deepfakes of public figures
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FD, OUT = Path("features"), Path("features_v2")
CONDS = ["mp3_32k", "opus_16k", "gsm_phone", "noise_10dB", "trimmed"]


def pick(df, n, rng):
    return df.iloc[np.sort(rng.choice(len(df), min(n, len(df)), replace=False))]


def main() -> None:
    rng = np.random.default_rng(2026)
    OUT.mkdir(exist_ok=True)
    tr, dv, te = (pd.read_csv(FD / f"{s}_meta.csv").reset_index(names="row")
                  for s in ("train", "validation", "test"))
    rows = []

    def add(df, set_name, source, cond="clean"):
        d = df[["row", "label", "attack", "speaker"]].copy()
        d["set"], d["source"], d["condition"] = set_name, source, cond
        rows.append(d)

    train = pd.concat([tr[tr.label == 1]] + [pick(tr[tr.attack == a], 430, rng)
                                             for a in sorted(tr.attack.unique()) if a != "bonafide"])
    add(train, "train", "asv_train")
    add(train, "train_aug", "asv_train", "random_aug")
    add(pd.concat([pick(train[train.label == 1], 400, rng), pick(train[train.label == 0], 400, rng)]),
        "pilot", "asv_train")
    dev = pd.concat([pick(dv[dv.label == 1], 1000, rng), pick(dv[dv.label == 0], 1000, rng)])
    add(dev, "dev", "asv_dev")
    add(pd.concat([pick(dev[dev.label == 1], 400, rng), pick(dev[dev.label == 0], 400, rng)]),
        "pilot_dev", "asv_dev")
    ev = pd.concat([pick(te[te.label == 1], 1500, rng)] + [pick(te[te.attack == a], 150, rng)
                                                           for a in sorted(te.attack.unique()) if a != "bonafide"])
    add(ev, "eval", "asv_eval")
    ev_sub = pd.concat([pick(ev[ev.label == 1], 500, rng)] +
                       [pick(ev[ev.attack == a], 39 if i < 6 else 38, rng)
                        for i, a in enumerate(sorted(a for a in ev.attack.unique() if a != "bonafide"))])
    for c in CONDS:
        add(ev_sub, f"eval_{c}", "asv_eval", c)

    itw = []
    for shard in ("itw_0", "itw_4"):
        t = pq.read_table(f"../data_itw/{shard}.parquet", columns=["label", "notes"]).to_pandas()
        itw.append(pd.DataFrame({"row": np.arange(len(t)), "label": 1 - t.label.to_numpy(),
                                 "attack": np.where(t.label == 0, "bonafide", "itw_deepfake"),
                                 "speaker": [json.loads(n)["speaker"] for n in t.notes],
                                 "shard": shard}))
    itw = pd.concat(itw, ignore_index=True)
    itw = pd.concat([pick(itw[itw.label == 1], 2400, rng), pick(itw[itw.label == 0], 2400, rng)])
    d = itw[["row", "label", "attack", "speaker"]].copy()
    d["set"], d["source"], d["condition"] = "itw", itw.shard.to_numpy(), "clean"
    rows.append(d)

    man = pd.concat(rows, ignore_index=True)
    man.to_csv(OUT / "manifest.csv", index=False)
    print(man.groupby(["set", "label"]).size().unstack().to_string())
    print("total clips:", len(man))


if __name__ == "__main__":
    main()
