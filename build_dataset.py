#!/usr/bin/env python3
"""ARC Forecast — build the modeling dataset from raw collected data.

Turns the raw per-area `readings` (irregular, ~hourly sensor updates) into a
regular hourly grid per area, attaches the proj.md 3c features (recent-count
lags, same-time-yesterday / last-week, calendar flags, weather), and emits
one long-format row per (area, origin_hour, horizon) with the label = occupancy
at origin+horizon. Open hours only; stale sensors dropped.

Occupancy is expressed as PERCENTAGE POINTS OF CAPACITY (0-100+), so MAE on the
label is directly "pp of capacity" as the project requires.

Outputs (in data/):
  dataset.csv          long format, labeled rows (for baselines / training)
  dataset_current.csv  latest feature rows incl. unlabeled (tangible preview)

Stdlib + numpy only.
"""

import csv
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
    LOCAL = ZoneInfo("America/Chicago")
except Exception:
    LOCAL = None

DIR = Path(__file__).resolve().parent
DB = DIR / "data" / "arc.db"
OUT = DIR / "data" / "dataset.csv"
OUT_CUR = DIR / "data" / "dataset_current.csv"

STALE_MIN = 90          # at hour H, a valid reading older than this => gap
FRESH_MAX_MIN = 120     # drop readings whose sensor timestamp lags the poll
                        # (first_seen_at) by more than this: broken/stale sensor
WEATHER_TOL_MIN = 90    # match an observation within this of hour H
HORIZONS = range(1, 7)  # 1..6 hours ahead
SEM_START = datetime(2026, 8, 24)   # Fall 2026 instruction begins (Mon)

LAGS = {"lag1": 1, "lag2": 2, "lag3": 3, "yday": 24, "lweek": 168}


def parse_naive(s):
    """Parse the sensor's local naive timestamp (may have fractional secs)."""
    return datetime.fromisoformat(s)


def floor_hour(dt):
    return dt.replace(minute=0, second=0, microsecond=0)


def load_readings(conn):
    """area_id -> dict(hour_datetime -> (occ_pp, is_open)) on an hourly grid."""
    rows = conn.execute(
        """SELECT location_id, location_name, facility_name, total_capacity,
                  last_count, is_closed, last_updated, first_seen_at
           FROM readings WHERE total_capacity > 0""").fetchall()
    by_area, meta, dropped = {}, {}, 0
    for lid, lname, fac, cap, cnt, closed, lu, seen in rows:
        try:
            ts = parse_naive(lu)
            seen_ts = parse_naive(seen)
        except (ValueError, TypeError):
            continue
        # stale/broken sensor: its reading lagged far behind when we polled it
        if (seen_ts - ts).total_seconds() / 60.0 > FRESH_MAX_MIN:
            dropped += 1
            continue
        by_area.setdefault(lid, []).append((ts, cnt, cap, closed))
        meta[lid] = (lname, fac, cap)
    if dropped:
        print(f"dropped {dropped} stale-sensor reading(s) "
              f"(last_updated lagged poll by >{FRESH_MAX_MIN} min)")

    grid = {}
    for lid, recs in by_area.items():
        recs.sort()
        tmin = floor_hour(recs[0][0])
        tmax = floor_hour(recs[-1][0]) + timedelta(hours=1)
        series, j = {}, 0
        H = tmin
        while H <= tmax:
            # latest reading with ts <= H
            best = None
            for ts, cnt, cap, closed in recs:
                if ts <= H:
                    best = (ts, cnt, cap, closed)
                else:
                    break
            if best is not None:
                ts, cnt, cap, closed = best
                age = (H - ts).total_seconds() / 60.0
                if age <= STALE_MIN and not closed:
                    series[H] = (100.0 * cnt / cap, True)
            H += timedelta(hours=1)
        grid[lid] = series
    return grid, meta


def load_calendar():
    cal = {}
    p = DIR / "data" / "calendar.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            cal[r["date"]] = r
    return cal


def load_weather(conn):
    """Sorted list of (local_naive_hour_dt, temp_c, precip_mm)."""
    out = []
    for obs_time, temp_c, precip in conn.execute(
            "SELECT obs_time, temp_c, precip_last_hour_mm FROM weather_obs"):
        try:
            dt = datetime.fromisoformat(obs_time)  # tz-aware UTC
        except ValueError:
            continue
        if LOCAL is not None and dt.tzinfo is not None:
            dt = dt.astimezone(LOCAL).replace(tzinfo=None)
        elif dt.tzinfo is not None:
            dt = (dt + timedelta(hours=-6)).replace(tzinfo=None)  # CST fallback
        # NWS reports precipitationLastHour as null on dry hours (not 0), so a
        # matched observation with null precip means "no measurable precip" = 0.0.
        out.append((dt, temp_c, 0.0 if precip is None else precip))
    out.sort()
    return out


def weather_at(weather, H):
    """Nearest observation within WEATHER_TOL_MIN of hour H."""
    best, bestd = None, None
    for dt, t, p in weather:
        d = abs((dt - H).total_seconds()) / 60.0
        if bestd is None or d < bestd:
            best, bestd = (t, p), d
    if best is None or bestd > WEATHER_TOL_MIN:
        return (None, None)
    return best


def week_of_sem(dt):
    return (dt.date() - SEM_START.date()).days // 7 + 1


FIELDS = [
    "location_id", "facility", "location_name", "capacity",
    "origin_time", "horizon", "y_occ_pp",            # label
    "occ_now", "lag1", "lag2", "lag3", "yday", "lweek",
    "hour", "weekday", "week_of_sem",
    "is_break", "is_reading_day", "is_finals", "home_game",
    "temp_c", "precip_mm",
]


def feature_row(lid, meta, series, cal, weather, H, horizon):
    occ_now = series.get(H, (None, None))[0]
    if occ_now is None:
        return None  # origin must be an open, fresh hour
    lname, fac, cap = meta[lid]
    cd = cal.get(H.date().isoformat(), {})
    temp_c, precip = weather_at(weather, H)
    y = None
    if horizon is not None:
        y = series.get(H + timedelta(hours=horizon), (None, None))[0]
    return {
        "location_id": lid, "facility": fac, "location_name": lname,
        "capacity": cap, "origin_time": H.isoformat(), "horizon": horizon,
        "y_occ_pp": "" if y is None else round(y, 3),
        "occ_now": round(occ_now, 3),
        "lag1": _g(series, H, 1), "lag2": _g(series, H, 2), "lag3": _g(series, H, 3),
        "yday": _g(series, H, 24), "lweek": _g(series, H, 168),
        "hour": H.hour, "weekday": H.weekday(), "week_of_sem": week_of_sem(H),
        "is_break": cd.get("is_break", ""), "is_reading_day": cd.get("is_reading_day", ""),
        "is_finals": cd.get("is_finals", ""), "home_game": cd.get("home_game", ""),
        "temp_c": "" if temp_c is None else temp_c,
        "precip_mm": "" if precip is None else precip,
    }


def _g(series, H, back):
    v = series.get(H - timedelta(hours=back), (None, None))[0]
    return "" if v is None else round(v, 3)


def main():
    conn = sqlite3.connect(DB)
    grid, meta = load_readings(conn)
    cal = load_calendar()
    weather = load_weather(conn)
    conn.close()

    labeled, current = [], []
    for lid, series in grid.items():
        for H in sorted(series):
            # labeled rows: one per horizon that has a future label
            for h in HORIZONS:
                row = feature_row(lid, meta, series, cal, weather, H, h)
                if row and row["y_occ_pp"] != "":
                    labeled.append(row)
            # current/preview: the feature vector at this hour (label-agnostic)
            cur = feature_row(lid, meta, series, cal, weather, H, None)
            if cur:
                current.append(cur)

    _write(OUT, labeled)
    _write(OUT_CUR, current)

    print(f"grid: {len(grid)} areas, "
          f"{sum(len(s) for s in grid.values())} open area-hours")
    print(f"labeled rows (area x origin x horizon): {len(labeled)}  -> {OUT.name}")
    print(f"current feature rows:                   {len(current)}  -> {OUT_CUR.name}")
    if current:
        c = current[-1]
        print("\nexample feature row (latest open hour):")
        for k in ("location_name", "origin_time", "occ_now", "lag1", "yday",
                  "hour", "weekday", "week_of_sem", "is_finals", "home_game",
                  "temp_c", "precip_mm"):
            print(f"   {k:14s} {c[k]}")
    if not labeled:
        print("\n(no labeled rows yet — expected until >=7h of history accrues; "
              "pipeline/joins validated)")


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
