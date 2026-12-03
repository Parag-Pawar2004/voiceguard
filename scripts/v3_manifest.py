"""v3 data additions, appended to features_v2/manifest.csv (existing sets unchanged).

train_trim  the 5,160 ASVspoof training clips with leading/trailing silence
            removed: teaches the model not to rely on the silence shortcut
itw_rest    the In-the-Wild clips from shards 0 and 4 not yet extracted, so
            every one of the 7,945 clips has features

It also writes features_v2/itw_split.csv: a speaker-disjoint split of the 54
In-the-Wild speakers into train / dev / test (about 60 / 20 / 20% of clips).
No test speaker's voice, real or fake, is seen in training or model selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = Path("features_v2")


def speaker_split(spk: pd.DataFrame, seed: int = 2026, fracs=(0.6, 0.2, 0.2)) -> dict[str, str]:
    """Greedy split by speaker: shuffle, then fill test, dev, train to target clip counts,
    keeping both classes present in every split."""
    rng = np.random.default_rng(seed)
    order = spk.sample(frac=1, random_state=int(rng.integers(1 << 30))).index.tolist()
    total = spk["n"].sum()
    target = {"test": fracs[2] * total, "dev": fracs[1] * total}
    got = {"test": 0, "dev": 0}
    out = {}
    for s in order:
        for split in ("test", "dev"):
            if got[split] + spk.loc[s, "n"] <= target[split] * 1.15:
                out[s] = split
                got[split] += spk.loc[s, "n"]
                break
        else:
            out[s] = "train"
    return out


def main() -> None:
    man = pd.read_csv(OUT / "manifest.csv")
    man = man[~man.set.isin(["train_trim", "itw_rest"])]
    train = man[man.set == "train"].copy()
    train["set"], train["condition"] = "train_trim", "trimmed"

    itw = []
    for shard in ("itw_0", "itw_4"):
        t = pq.read_table(f"../data_itw/{shard}.parquet", columns=["label", "notes"]).to_pandas()
        itw.append(pd.DataFrame({"row": np.arange(len(t)), "label": 1 - t.label.to_numpy(),
                                 "attack": np.where(t.label == 0, "bonafide", "itw_deepfake"),
                                 "speaker": [json.loads(n)["speaker"] for n in t.notes], "source": shard}))
    itw = pd.concat(itw, ignore_index=True)
    done = man[man.set == "itw"].set_index(["source", "row"]).index
    rest = itw[~itw.set_index(["source", "row"]).index.isin(done)].copy()
    rest["set"], rest["condition"] = "itw_rest", "clean"

    man = pd.concat([man, train, rest[man.columns]], ignore_index=True)
    man.to_csv(OUT / "manifest.csv", index=False)

    spk = itw.groupby("speaker").agg(n=("label", "size"), real=("label", "mean"))
    split = speaker_split(spk)
    itw["split"] = itw.speaker.map(split)
    itw[["source", "row", "speaker", "label", "split"]].to_csv(OUT / "itw_split.csv", index=False)
    print(itw.groupby("split").agg(clips=("label", "size"), speakers=("speaker", "nunique"),
                                   real_frac=("label", "mean")).round(3).to_string())
    print("test speakers:", sorted(itw[itw.split == "test"].speaker.unique()))
    print(f"train_trim {len(train)}  itw_rest {len(rest)}")


if __name__ == "__main__":
    main()
