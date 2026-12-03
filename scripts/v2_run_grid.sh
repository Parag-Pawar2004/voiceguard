#!/bin/bash
# Full v2 training grid (3 seeds each) followed by evaluation and export.
set -e
T="python3 scripts/v2_train.py --seeds 0 1 2"
for loss in bce ocsoftmax; do
  $T --backend wls --data clean --loss $loss --epochs 25
  $T --backend wls --data aug   --loss $loss --epochs 25
  $T --backend wls --data aug   --loss $loss --epochs 25 --max-layer 6
done
for data in clean aug; do for loss in bce ocsoftmax; do
  $T --backend attn --data $data --loss $loss --epochs 20
done; done
python3 scripts/v2_evaluate.py
python3 scripts/v2_export.py
