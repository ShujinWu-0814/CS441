#!/usr/bin/env bash
# One-shot model freeze for ARC Forecast.
# Scheduled via `at` to run in the overnight closed-gym gap (no readings
# 23:00-06:00), so the train/test boundary falls cleanly at the Dec 2/3 edge:
# all of Dec 2 goes into training, Dec 3 onward is the untouched test set.
# Idempotent: refuses to re-freeze if models/FROZEN_AT already exists.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p logs
exec >> logs/freeze.log 2>&1

echo "=== freeze.sh start $(date '+%Y-%m-%dT%H:%M:%S %Z') ==="

if [[ -f models/FROZEN_AT ]]; then
    echo "already frozen: $(cat models/FROZEN_AT)"
    echo "skipping (delete models/FROZEN_AT to re-freeze)"
    echo "=== freeze.sh done (skipped) ==="
    exit 0
fi

# 1. rebuild the dataset from the latest arc.db (captures all of Dec 2)
python3 build_dataset.py

# 2. record the train/test cutoff = latest origin_time now in the training set
CUT=$("$PY" -c "import csv; print(max((r['origin_time'] for r in csv.DictReader(open('data/dataset.csv'))), default=''))")
echo "train/test cutoff (max origin_time in training set): $CUT"

# 3. refit all models on all rows and overwrite models/frozen.joblib
"$PY" train_eval.py --data data/dataset.csv --save-models models

# 4. snapshot the frozen-version dev metrics so the nightly pipeline cannot
#    overwrite the frozen baseline later
rm -rf results_frozen
cp -r results results_frozen

# 5. stamp the freeze (this marker also guards against a second run)
STAMP="$(date '+%Y-%m-%dT%H:%M:%S %Z') cutoff=$CUT"
echo "$STAMP" > models/FROZEN_AT
echo "frozen model: $(ls -la --time-style=+%Y-%m-%dT%H:%M models/frozen.joblib)"
echo "=== freeze.sh done: $STAMP ==="
