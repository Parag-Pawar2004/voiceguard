#!/bin/bash
# Attention back-end grid: 3 seeds per config. Augmented data is 2x larger, so fewer epochs.
set -e
for loss in bce ocsoftmax; do
  python3 scripts/v2_train.py --seeds 0 1 2 --backend attn --data clean --loss $loss --epochs 12
  python3 scripts/v2_train.py --seeds 0 1 2 --backend attn --data aug --loss $loss --epochs 10
done
python3 scripts/v2_evaluate.py
