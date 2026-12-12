#!/usr/bin/env python3
"""ARC Forecast — quick data health check. Run anytime: python3 inspect.py"""

import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "arc.db"


def q(c, sql, args=()):
    return c.execute(sql, args).fetchall()


def main():
    if not DB_PATH.exists():
        print("no database yet:", DB_PATH)
        return
    c = sqlite3.connect(DB_PATH)

    n_read = q(c, "SELECT COUNT(*) FROM readings")[0][0]
    n_area = q(c, "SELECT COUNT(DISTINCT location_id) FROM readings")[0][0]
    span = q(c, "SELECT MIN(last_updated), MAX(last_updated) FROM readings")[0]
    print("=" * 60)
    print(f"readings:        {n_read:,} rows across {n_area} areas")
    print(f"sensor span:     {span[0]}  ->  {span[1]}")

    polls = q(c, "SELECT COUNT(*), SUM(ok), MIN(polled_at), MAX(polled_at) "
                 "FROM poll_log")[0]
    fails = q(c, "SELECT COUNT(*) FROM poll_log WHERE ok=0")[0][0]
    print(f"polls:           {polls[0]} total, {polls[1] or 0} ok, {fails} failed")
    print(f"poll span:       {polls[2]}  ->  {polls[3]}")
    if fails:
        print("  recent failures:")
        for r in q(c, "SELECT polled_at, http_status, error FROM poll_log "
                      "WHERE ok=0 ORDER BY polled_at DESC LIMIT 5"):
            print("   ", r)

    print("-" * 60)
    print("rows per facility:")
    for fac, n, areas in q(
        c, "SELECT facility_name, COUNT(*), COUNT(DISTINCT location_id) "
           "FROM readings GROUP BY facility_name ORDER BY 2 DESC"):
        print(f"  {fac:28s} {n:6,} rows  {areas:3d} areas")

    print("-" * 60)
    print("latest reading per ARC area (count / capacity):")
    rows = q(c, """
        SELECT location_name, last_count, total_capacity, is_closed, last_updated
        FROM readings r
        WHERE facility_name='ARC' AND last_updated = (
            SELECT MAX(last_updated) FROM readings
            WHERE location_id = r.location_id)
        ORDER BY location_name""")
    for name, cnt, cap, closed, lu in rows:
        pct = f"{100*cnt/cap:4.0f}%" if cap else "  - "
        flag = " [CLOSED]" if closed else ""
        print(f"  {(name or '').strip():34s} {cnt:4d}/{cap or 0:<4d} {pct}{flag}")

    print("-" * 60)
    try:
        o = q(c, "SELECT COUNT(*), MIN(obs_time), MAX(obs_time) FROM weather_obs")[0]
        print(f"weather_obs:     {o[0]:,} rows  {o[1]}  ->  {o[2]}")
    except sqlite3.OperationalError:
        print("weather_obs:     (none yet)")
    try:
        f = q(c, "SELECT COUNT(*), COUNT(DISTINCT forecast_time) FROM weather_forecast")[0]
        print(f"weather_forecast:{f[0]:,} rows ({f[1]} distinct target hours)")
    except sqlite3.OperationalError:
        print("weather_forecast:(none yet)")

    for tbl in ("history_week", "history_day"):
        try:
            n = q(c, f"SELECT COUNT(*) FROM {tbl}")[0][0]
            print(f"{tbl}: {n:,} rows")
        except sqlite3.OperationalError:
            pass

    backups = sorted((DB_PATH.parent / "backups").glob("arc-*.db")) \
        if (DB_PATH.parent / "backups").exists() else []
    print(f"backups:         {len(backups)}" +
          (f" (latest {backups[-1].name})" if backups else ""))
    print("=" * 60)
    c.close()


if __name__ == "__main__":
    main()
