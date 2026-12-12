#!/usr/bin/env python3
"""ARC Forecast — collection watchdog.

Checks that the gym + weather feeds are still being collected and flags silent
failures (the one irrecoverable risk). Appends a status line to
logs/health-daily.log; writes logs/ALERT.txt when something looks wrong and
removes it when healthy. Stdlib only — safe from cron.

Run manually anytime:  python3 watchdog.py
"""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

DIR = Path(__file__).resolve().parent
DB = DIR / "data" / "arc.db"
LOG = DIR / "logs" / "health-daily.log"
ALERT = DIR / "logs" / "ALERT.txt"

# expectations: gym polls every 15 min (~96/day), weather hourly (~24/day)
GYM_MAX_GAP_MIN = 40          # last gym poll should be newer than this
GYM_MIN_PER_DAY = 80          # allow some slack below the ideal 96
WEATHER_MAX_GAP_H = 3         # last weather obs ingest within this many hours


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    problems = []

    if not DB.exists():
        problems.append("database missing")
        _emit(now, problems, {})
        return 1

    c = sqlite3.connect(DB)
    # --- gym polls ---
    last_poll = c.execute("SELECT MAX(polled_at) FROM poll_log").fetchone()[0]
    first_poll = c.execute("SELECT MIN(polled_at) FROM poll_log").fetchone()[0]
    day_ago = (now - timedelta(days=1)).isoformat()
    polls_24h = c.execute(
        "SELECT COUNT(*) FROM poll_log WHERE polled_at >= ? AND ok=1",
        (day_ago,)).fetchone()[0]
    fails_24h = c.execute(
        "SELECT COUNT(*) FROM poll_log WHERE polled_at >= ? AND ok=0",
        (day_ago,)).fetchone()[0]
    readings = c.execute("SELECT COUNT(*) FROM readings").fetchone()[0]

    if last_poll:
        gap = (now - datetime.fromisoformat(last_poll)).total_seconds() / 60
        if gap > GYM_MAX_GAP_MIN:
            problems.append(f"gym: no poll for {gap:.0f} min (cron stalled?)")
    else:
        problems.append("gym: no polls recorded")
    # only enforce the daily-count floor once we've had a full day to fill it
    warmed_up = first_poll and (
        now - datetime.fromisoformat(first_poll)) > timedelta(hours=24)
    if warmed_up and polls_24h < GYM_MIN_PER_DAY:
        problems.append(f"gym: only {polls_24h} ok polls in 24h (expect ~96)")
    if fails_24h:
        problems.append(f"gym: {fails_24h} failed polls in 24h")

    # --- weather ---
    stats = {"last_poll": last_poll, "polls_24h": polls_24h,
             "fails_24h": fails_24h, "readings": readings}
    try:
        # exclude the one-time 'backfill' sentinel; keep real ISO poll stamps
        wlast = c.execute(
            "SELECT MAX(polled_at) FROM weather_obs WHERE polled_at GLOB '2*'"
        ).fetchone()[0]
        if wlast:
            wgap = (now - datetime.fromisoformat(wlast)).total_seconds() / 3600
            stats["weather_gap_h"] = round(wgap, 1)
            if wgap > WEATHER_MAX_GAP_H:
                problems.append(f"weather: no ingest for {wgap:.1f} h")
        else:
            problems.append("weather: no cron-ingested observations yet")
    except (sqlite3.OperationalError, ValueError):
        problems.append("weather: table missing or unreadable")
    c.close()

    _emit(now, problems, stats)
    return 1 if problems else 0


def _emit(now, problems, stats):
    status = "OK" if not problems else "ALERT"
    line = (f"[{now.isoformat(timespec='seconds')}] {status}  "
            f"readings={stats.get('readings','?')} "
            f"polls_24h={stats.get('polls_24h','?')} "
            f"last_poll={stats.get('last_poll','?')} "
            f"weather_gap_h={stats.get('weather_gap_h','?')}")
    if problems:
        line += "  :: " + "; ".join(problems)
    with open(LOG, "a") as f:
        f.write(line + "\n")
    if problems:
        with open(ALERT, "w") as f:
            f.write(line + "\n\nInvestigate: check `crontab -l`, is the cron "
                    "daemon running (pgrep cron), and logs/collect.log.\n")
    elif ALERT.exists():
        ALERT.unlink()
    print(line)


if __name__ == "__main__":
    import sys
    sys.exit(main())
