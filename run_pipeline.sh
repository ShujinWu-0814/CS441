#!/usr/bin/env bash
# Rebuild the dataset from collected data and run train/eval/ablation.
# Usage: ./run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

python3 build_dataset.py                 # stdlib; rebuilds data/dataset.csv
"$PY" train_eval.py --data data/dataset.csv
