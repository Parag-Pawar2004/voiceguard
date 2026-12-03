#!/bin/bash
# Full pipeline after scripts/prepare_data.py has cached features.
set -e
python3 scripts/train.py --variant raw --epochs 8
python3 scripts/train.py --variant trimmed --epochs 8
python3 scripts/gmm_baseline.py --variant raw
python3 scripts/evaluate.py
