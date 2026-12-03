#!/bin/bash
# v3: deployed config (3 seeds), two ablations (2 seeds each), then evaluation.
set -e
T="python3 scripts/v3_train.py --epochs 10 --per-epoch 9600"
$T --model dual --data full --seeds 0 1 2
$T --model dual --data asv  --seeds 0 1
$T --model seq  --data full --seeds 0 1
python3 scripts/v3_evaluate.py
