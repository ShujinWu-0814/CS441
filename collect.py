#!/usr/bin/env python3
"""ARC Forecast — occupancy collector.

Polls the UIUC Campus Rec live-count JSON endpoint (Connect2Concepts / GoBoard)
and stores one row per distinct sensor reading in SQLite. De-duplicates by
(location_id, last_updated) so re-polling the same reading (counts refresh
roughly hourly, we poll every 15 min) does not create duplicates.

Stdlib only — safe to run from cron without a virtualenv.
"""

import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API_URL = (
    "https://goboardapi.azurewebsites.net/api/FacilityCount/GetCountsByAccount"
    "?AccountAPIKey=e3bdd941-602b-4f4a-b773-22f40adbc289"
)
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120 Safari/537.36"
)

DB_PATH = Path(__file__).resolve().parent / "data" / "arc.db"
BACKUP_DIR = DB_PATH.parent / "backups"

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    location_id        INTEGER NOT NULL,
    facility_name      TEXT,
    location_name      TEXT,
    total_capacity     INTEGER,
    last_count         INTEGER,
    count_participants INTEGER,
    percentage         REAL,
    is_closed          INTEGER,
    last_updated       TEXT NOT NULL,   -- sensor timestamp (Champaign local)
    first_seen_at      TEXT NOT NULL,   -- our poll time, local ISO (first insert)
    UNIQUE(location_id, last_updated)
);
CREATE INDEX IF NOT EXISTS idx_readings_loc_time
    ON readings(location_id, last_updated);

CREATE TABLE IF NOT EXISTS poll_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    polled_at     TEXT NOT NULL,
    ok            INTEGER NOT NULL,
    http_status   INTEGER,
    n_locations   INTEGER,
    n_new         INTEGER,
    error         TEXT
);
"""


def daily_backup(conn: sqlite3.Connection) -> None:
    """Once per day, snapshot the DB via sqlite's online backup API.

    No-op if today's snapshot already exists, so it's safe to call every poll.
    The data is irrecoverable, so a corrupt DB would otherwise lose everything.
    """
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    dest = BACKUP_DIR / f"arc-{stamp}.db"
    if dest.exists():
        return
    with sqlite3.connect(dest) as bk:
        conn.backup(bk)


def now_local_iso() -> str:
    # Machine TZ is America/Chicago (same as campus); keep naive-local to
    # match the sensor's LastUpdatedDateAndTime.
    return datetime.now().isoformat(timespec="seconds")


def fetch(url: str, retries: int = 3, backoff: float = 5.0):
    """Return (status, parsed_json). Raises on final failure."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = resp.getcode()
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            return status, data
        except (urllib.error.URLError, json.JSONDecodeError, OSError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise last_err


def to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> int:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(SCHEMA)

    polled_at = now_local_iso()
    ok, status, n_loc, n_new, err = 0, None, None, None, None

    try:
        status, data = fetch(API_URL)
        if not isinstance(data, list):
            raise ValueError(f"expected a JSON list, got {type(data).__name__}")
        n_loc = len(data)
        rows = []
        for r in data:
            lu = r.get("LastUpdatedDateAndTime")
            lid = to_int(r.get("LocationId"))
            if lid is None or not lu:
                continue  # skip unusable rows rather than poison the batch
            rows.append(
                (
                    lid,
                    r.get("FacilityName"),
                    r.get("LocationName"),
                    to_int(r.get("TotalCapacity")),
                    to_int(r.get("LastCount")),
                    to_int(r.get("CountOfParticipants")),
                    to_float(r.get("PercetageCapacity")),  # vendor's spelling
                    1 if r.get("IsClosed") else 0,
                    lu,
                    polled_at,
                )
            )
        before = conn.total_changes
        conn.executemany(
            """INSERT OR IGNORE INTO readings
               (location_id, facility_name, location_name, total_capacity,
                last_count, count_participants, percentage, is_closed,
                last_updated, first_seen_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        n_new = conn.total_changes - before
        ok = 1
    except Exception as e:  # log the failure, never crash the cron silently
        err = f"{type(e).__name__}: {e}"

    conn.execute(
        """INSERT INTO poll_log
           (polled_at, ok, http_status, n_locations, n_new, error)
           VALUES (?,?,?,?,?,?)""",
        (polled_at, ok, status, n_loc, n_new, err),
    )
    conn.commit()

    if ok:
        try:
            daily_backup(conn)
        except Exception as e:  # a failed backup must never fail collection
            print(f"[{polled_at}] backup warning: {e}", flush=True)

    conn.close()

    msg = (
        f"[{polled_at}] ok={ok} http={status} locations={n_loc} "
        f"new_rows={n_new}" + (f" error={err}" if err else "")
    )
    print(msg, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
