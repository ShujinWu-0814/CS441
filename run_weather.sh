#!/usr/bin/env bash
# Cron wrapper for the NWS weather collector.
set -euo pipefail
DIR="/shared/nas/data/m1/shujinwu/cs441/arc_forecast"
mkdir -p "$DIR/logs"
/usr/bin/python3 "$DIR/weather.py" >> "$DIR/logs/weather.log" 2>&1
