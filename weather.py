#!/usr/bin/env python3
"""ARC Forecast — NWS weather collector.

Collects two things into the same SQLite DB as the gym feed:
  1. OBSERVATIONS from station KCMI (University of Illinois - Willard, on campus):
     the actual temp / precip used as training features (proj.md 3c). NWS only
     retains ~7 days of observations, so this is irrecoverable if not polled.
     The list endpoint returns the last week, so the first run backfills it.
  2. HOURLY FORECAST for the ARC gridpoint (ILX 96,72): what a deployed model
     would actually have at prediction time. Logged prospectively because the
     forecast *as it was issued* cannot be recovered later.

Run hourly from cron. Stdlib only.

Note units: observations are degC, forecast is degF (columns named accordingly).
Timestamps are stored as the raw NWS ISO strings (obs are UTC, forecast local).
"""

import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

STATION = "KCMI"
GRID = "ILX/96,72"
OBS_URL = f"https://api.weather.gov/stations/{STATION}/observations?limit=170"
FC_URL = f"https://api.weather.gov/gridpoints/{GRID}/forecast/hourly"
FORECAST_HOURS_KEPT = 24  # store next 24h of the hourly forecast each run

USER_AGENT = "(ARC-Forecast CS441 project, yangyichen6666@gmail.com)"
DB_PATH = Path(__file__).resolve().parent / "data" / "arc.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS weather_obs (
    obs_time        TEXT PRIMARY KEY,   -- NWS observation timestamp (UTC)
    temp_c          REAL,
    precip_last_hour_mm REAL,
    humidity_pct    REAL,
    wind_kmh        REAL,
    description     TEXT,
    polled_at       TEXT
);
CREATE TABLE IF NOT EXISTS weather_forecast (
    forecast_time   TEXT,               -- the hour the forecast is for (local)
    issued_hour     TEXT,               -- poll time truncated to the hour
    temp_f          REAL,
    precip_prob_pct REAL,
    short_forecast  TEXT,
    polled_at       TEXT,
    UNIQUE(forecast_time, issued_hour)
);
"""


def get_json(url: str, retries: int = 3, backoff: float = 5.0):
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, json.JSONDecodeError, OSError) as e:
            last = e
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise last


def val(node):
    """Unwrap NWS {'value': x, ...} nodes to x (or None)."""
    return node.get("value") if isinstance(node, dict) else node


def collect_obs(conn, polled_at):
    feats = get_json(OBS_URL).get("features", [])
    rows = []
    for f in feats:
        p = f.get("properties", {})
        ts = p.get("timestamp")
        if not ts:
            continue
        rows.append((
            ts, val(p.get("temperature")), val(p.get("precipitationLastHour")),
            val(p.get("relativeHumidity")), val(p.get("windSpeed")),
            p.get("textDescription"), polled_at,
        ))
    before = conn.total_changes
    conn.executemany(
        """INSERT OR IGNORE INTO weather_obs
           (obs_time, temp_c, precip_last_hour_mm, humidity_pct, wind_kmh,
            description, polled_at) VALUES (?,?,?,?,?,?,?)""", rows)
    return len(rows), conn.total_changes - before


def collect_forecast(conn, polled_at):
    issued_hour = polled_at[:13]  # YYYY-MM-DDTHH
    periods = get_json(FC_URL).get("properties", {}).get("periods", [])
    rows = []
    for p in periods[:FORECAST_HOURS_KEPT]:
        rows.append((
            p.get("startTime"), issued_hour, p.get("temperature"),
            val(p.get("probabilityOfPrecipitation")), p.get("shortForecast"),
            polled_at,
        ))
    before = conn.total_changes
    conn.executemany(
        """INSERT OR IGNORE INTO weather_forecast
           (forecast_time, issued_hour, temp_f, precip_prob_pct,
            short_forecast, polled_at) VALUES (?,?,?,?,?,?)""", rows)
    return len(rows), conn.total_changes - before


def main() -> int:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(SCHEMA)
    polled_at = datetime.now().isoformat(timespec="seconds")

    parts = []
    for label, fn in (("obs", collect_obs), ("forecast", collect_forecast)):
        try:
            seen, new = fn(conn, polled_at)
            parts.append(f"{label}: {seen} seen / {new} new")
        except Exception as e:
            parts.append(f"{label}: FAILED {type(e).__name__}: {e}")
    conn.commit()
    conn.close()
    print(f"[{polled_at}] " + " | ".join(parts), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
