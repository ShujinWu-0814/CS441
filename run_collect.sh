#!/usr/bin/env bash
# Cron wrapper: runs the collector with absolute paths and appends to a log.
# Cron has a minimal environment, so we hard-code everything it needs.
set -euo pipefail
DIR="/shared/nas/data/m1/shujinwu/cs441/arc_forecast"
mkdir -p "$DIR/logs"
/usr/bin/python3 "$DIR/collect.py" >> "$DIR/logs/collect.log" 2>&1
