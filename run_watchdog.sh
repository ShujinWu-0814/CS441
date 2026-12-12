#!/usr/bin/env bash
# Cron wrapper for the collection watchdog.
set -euo pipefail
/usr/bin/python3 /shared/nas/data/m1/shujinwu/cs441/arc_forecast/watchdog.py >/dev/null 2>&1 || true
