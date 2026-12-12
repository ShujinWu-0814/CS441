#!/usr/bin/env python3
"""ARC Forecast — one-off historical backfill.

Campus Rec exposes a facility-level historical occupancy endpoint (the one
proj.md hoped to use). It is NOT per-area — it returns whole-facility
occupancy by weekday x hour (`week`, ~1 week lookback, includes academicWeek)
and today's intervals (`day`). Only ARC and CRCE are wired up in their site.

This is supplementary to the per-area live feed in collect.py: use it to seed
the seasonal weekday-hour baseline and to read off the academic-week number.
Run it occasionally (e.g. daily); each run stores a timestamped snapshot.

Stdlib only.
"""

import json
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

API_HOST = "apps.campusrec.illinois.edu/FacilityInfo"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120 Safari/537.36"
)

# facility GUIDs the historical endpoint accepts (from active.illinois.edu)
FACILITIES = {
    "ARC": "02e5e50d-71c6-4122-aa70-7c9d4e61c27a",
    "CRCE": "3b4297b0-703a-44bb-a02a-20fcb4bc5c78",
}

DB_PATH = Path(__file__).resolve().parent / "data" / "arc.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS history_week (
    facility      TEXT,
    academic_week INTEGER,
    day_of_week   INTEGER,          -- 1=Mon ... per the endpoint
    occupancy_scaled REAL,          -- 0-100 scaled, facility-level
    date          TEXT,             -- representative timestamp for the slot
    snapshot_at   TEXT,
    UNIQUE(facility, date)
);
CREATE TABLE IF NOT EXISTS history_day (
    facility          TEXT,
    date_interval_end TEXT,
    count             INTEGER,
    snapshot_at       TEXT,
    UNIQUE(facility, date_interval_end, snapshot_at)
);
"""


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def main() -> int:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    snap = datetime.now().isoformat(timespec="seconds")

    for fac, guid in FACILITIES.items():
        base = f"https://{API_HOST}/api/occupancy"
        try:
            week = get_json(f"{base}/week/{guid}")
            conn.executemany(
                """INSERT OR IGNORE INTO history_week
                   (facility, academic_week, day_of_week, occupancy_scaled,
                    date, snapshot_at) VALUES (?,?,?,?,?,?)""",
                [
                    (fac, r.get("academicWeek"), r.get("dayOfWeek"),
                     r.get("occupancyScaled"), r.get("date"), snap)
                    for r in week
                ],
            )
            day = get_json(f"{base}/day/{guid}")
            conn.executemany(
                """INSERT OR IGNORE INTO history_day
                   (facility, date_interval_end, count, snapshot_at)
                   VALUES (?,?,?,?)""",
                [(fac, r.get("dateIntervalEnd"), r.get("count"), snap)
                 for r in day],
            )
            print(f"{fac}: week={len(week)} day={len(day)} rows ingested")
        except (urllib.error.URLError, OSError, ValueError) as e:
            print(f"{fac}: FAILED {type(e).__name__}: {e}", file=sys.stderr)

    conn.commit()
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
