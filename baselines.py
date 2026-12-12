#!/usr/bin/env python3
"""ARC Forecast — non-ML baselines + evaluation harness.

Reads data/dataset.csv (from build_dataset.py) and reports MAE in percentage
points of capacity, per horizon, for the two reference forecasters in proj.md:

  persistence    : y_hat(H+h) = occupancy at H (the current count holds)
  seasonal-naive : y_hat(H+h) = mean occupancy for that area at the TARGET
                   hour's (weekday, hour-of-day), learned on the training split

Splits are by time (proj.md): the most recent `--val-days` of origins are the
validation set; the seasonal table is fit on the earlier training origins only.

`python3 baselines.py --selftest` verifies the metric/baseline math on a tiny
synthetic series with known answers — run it anytime to trust the harness.

Stdlib + numpy only.
"""

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "dataset.csv"


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        if r["y_occ_pp"] == "":
            continue
        rows.append({
            "area": int(r["location_id"]),
            "origin": datetime.fromisoformat(r["origin_time"]),
            "h": int(r["horizon"]),
            "y": float(r["y_occ_pp"]),
            "occ_now": float(r["occ_now"]) if r["occ_now"] != "" else None,
        })
    return rows


def time_split(rows, val_days):
    if not rows:
        return [], []
    cutoff = max(r["origin"] for r in rows) - timedelta(days=val_days)
    train = [r for r in rows if r["origin"] <= cutoff]
    val = [r for r in rows if r["origin"] > cutoff]
    return train, val


def fit_seasonal(train):
    """(area, target_weekday, target_hour) -> mean occupancy."""
    acc = defaultdict(list)
    for r in train:
        tgt = r["origin"] + timedelta(hours=r["h"])
        acc[(r["area"], tgt.weekday(), tgt.hour)].append(r["y"])
    return {k: float(np.mean(v)) for k, v in acc.items()}, _global_mean(train)


def _global_mean(rows):
    return float(np.mean([r["y"] for r in rows])) if rows else 0.0


def predict_seasonal(table, gmean, r):
    tgt = r["origin"] + timedelta(hours=r["h"])
    return table.get((r["area"], tgt.weekday(), tgt.hour), gmean)


def mae_by_horizon(rows, predict):
    err = defaultdict(list)
    for r in rows:
        yhat = predict(r)
        if yhat is None:
            continue
        err[r["h"]].append(abs(r["y"] - yhat))
    return {h: float(np.mean(e)) for h, e in sorted(err.items())}


def report(val, seasonal_tbl, gmean):
    pers = mae_by_horizon(val, lambda r: r["occ_now"])
    seas = mae_by_horizon(val, lambda r: predict_seasonal(seasonal_tbl, gmean, r))
    print(f"\nvalidation rows: {len(val)}")
    print(f"{'horizon':>7} {'persistence':>12} {'seasonal':>10} {'ratio s/p':>10}")
    for h in sorted(set(pers) | set(seas)):
        p, s = pers.get(h), seas.get(h)
        ratio = f"{s/p:.2f}" if (p and s is not None and p > 0) else "-"
        print(f"{h:>7} {('%.2f'%p) if p is not None else '-':>12} "
              f"{('%.2f'%s) if s is not None else '-':>10} {ratio:>10}")
    print("(MAE in percentage points of capacity; lower is better)")


def selftest():
    """Known-answer check of the metric + both baselines."""
    base = datetime(2026, 11, 2, 8)  # a Monday 08:00
    rows = []
    # area 1: occupancy rises 10pp/hour deterministically from a base per day
    for day in range(5):
        for hr in range(8):
            H = base + timedelta(days=day, hours=hr)
            occ_now = 10.0 * hr
            for h in (1, 2):
                rows.append({"area": 1, "origin": H, "h": h,
                             "y": 10.0 * (hr + h), "occ_now": occ_now})
    # persistence error at horizon h is exactly 10*h
    pers = mae_by_horizon(rows, lambda r: r["occ_now"])
    assert abs(pers[1] - 10.0) < 1e-9, pers
    assert abs(pers[2] - 20.0) < 1e-9, pers
    # seasonal fit on all rows: for a fixed (weekday,hour) target the y is
    # constant across days, so seasonal predicts it exactly -> MAE 0
    tbl, gmean = fit_seasonal(rows)
    seas = mae_by_horizon(rows, lambda r: predict_seasonal(tbl, gmean, r))
    assert abs(seas[1]) < 1e-9 and abs(seas[2]) < 1e-9, seas
    # time split sanity
    tr, va = time_split(rows, val_days=1)
    assert tr and va and all(r["origin"] <= max(x["origin"] for x in rows)
                             - timedelta(days=1) for r in tr)
    print("selftest OK: persistence MAE = {10*h}, seasonal MAE = 0, split sane")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--val-days", type=float, default=1.0)
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if not DATA.exists():
        print(f"no dataset at {DATA}; run build_dataset.py first")
        return 1
    rows = load(DATA)
    if not rows:
        print("dataset has 0 labeled rows yet — need >=7h of accrued history.")
        print("harness is ready; verify the math now with:  "
              "python3 baselines.py --selftest")
        return 0
    train, val = time_split(rows, args.val_days)
    tbl, gmean = fit_seasonal(train or rows)
    report(val or rows, tbl, gmean)
    return 0


if __name__ == "__main__":
    sys.exit(main())
