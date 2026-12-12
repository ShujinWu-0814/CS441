#!/usr/bin/env python3
"""ARC Forecast — build the academic/athletics calendar CSV (proj.md 3c flags).

Hand-encoded from public sources; dates are TENTATIVE — spot-check against the
official sources before freezing models:
  - UIUC Registrar Fall 2026 academic calendar
  - fightingillini.com football & men's basketball schedules

Emits calendar.csv with one row per day over the collection + test window.
Feature code can left-join readings on the date to attach these flags.
"""

import csv
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "calendar.csv"

START, END = date(2026, 11, 1), date(2026, 12, 31)

# --- UIUC Fall 2026 academic calendar -------------------------------------
# Instruction ends Wed Dec 9; Thanksgiving/fall break Sat Nov 21 -> classes
# resume Mon Nov 30; Reading Day Thu Dec 10; finals Fri Dec 11 - Thu Dec 17.
BREAK_DAYS = {date(2026, 11, d) for d in range(21, 30)}      # Nov 21-29
READING_DAY = {date(2026, 12, 10)}
FINALS_DAYS = {date(2026, 12, d) for d in range(11, 18)}     # Dec 11-17
LAST_CLASS_DAY = date(2026, 12, 9)

# --- Home games (State Farm Center / Memorial Stadium) --------------------
# value = short label; presence of a date => home_game flag is 1
HOME_GAMES = {
    date(2026, 11, 7):  "FB vs Nebraska",
    date(2026, 11, 13): "MBB vs Sam Houston",
    date(2026, 11, 20): "MBB vs Eastern Illinois",
    date(2026, 11, 21): "FB vs Iowa",
    date(2026, 11, 23): "MBB vs Winthrop",
    date(2026, 11, 27): "MBB vs Western Kentucky",
    date(2026, 12, 12): "MBB vs Penn State",
    date(2026, 12, 29): "MBB vs Seattle",
}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    d = START
    while d <= END:
        rows.append({
            "date": d.isoformat(),
            "day_of_week": d.strftime("%a"),
            "is_break": int(d in BREAK_DAYS),
            "is_reading_day": int(d in READING_DAY),
            "is_finals": int(d in FINALS_DAYS),
            "is_last_class_day": int(d == LAST_CLASS_DAY),
            "home_game": int(d in HOME_GAMES),
            "home_game_detail": HOME_GAMES.get(d, ""),
        })
        d += timedelta(days=1)

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} days -> {OUT}")
    print(f"  break days:  {sum(r['is_break'] for r in rows)}")
    print(f"  reading day: {sum(r['is_reading_day'] for r in rows)}")
    print(f"  finals days: {sum(r['is_finals'] for r in rows)}")
    print(f"  home games:  {sum(r['home_game'] for r in rows)}")


if __name__ == "__main__":
    main()
