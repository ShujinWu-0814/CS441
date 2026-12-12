#!/usr/bin/env python3
"""ARC Forecast — train, evaluate, ablate, and (later) test on frozen models.

Dev mode (default):
    .venv/bin/python train_eval.py --data data/dataset.csv
  Time-splits off the last --val-days as validation, trains persistence /
  seasonal / ridge / LightGBM, and reports MAE per horizon (+ ratio to the
  seasonal baseline), recommendation hit-rate & regret, and busy-band F1.
  Runs the weather / calendar / recent-count ablations on LightGBM. Saves
  tables to results/ and a MAE-vs-horizon plot.

Freeze (on ~Nov 28, after choosing features/params):
    .venv/bin/python train_eval.py --data data/dataset.csv --save-models models
  Refits every method on ALL rows and pickles them — the frozen artifacts.

Test (in December, on prospectively collected rows, models untouched):
    .venv/bin/python train_eval.py --load-models models --test-csv data/dataset_test.csv
  Loads the frozen models and reports the same metrics on the held-out test set,
  split into regular vs finals week.

Needs the .venv.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import joblib

import arcmodels as A

DIR = Path(__file__).resolve().parent
GROUPS = ("recent_count", "weather", "calendar")


def build_models(groups):
    return [A.Persistence(), A.SeasonalNaive(),
            A.RidgePerHorizon(groups), A.LightGBMAcrossAreas(groups)]


def evaluate(models, val):
    """-> (mae[method][h], rec[method], band[method]), predictions cached."""
    mae, rec, band = {}, {}, {}
    for m in models:
        yhat = m.predict(val)
        mae[m.name] = A.mae_by_horizon(val, yhat)
        rec[m.name] = A.recommendation_metrics(val, yhat)
        band[m.name] = A.band_metrics(val["y_occ_pp"].to_numpy(), yhat)
    return mae, rec, band


def fit_all(models, train, val):
    for m in models:
        if isinstance(m, A.LightGBMAcrossAreas):
            m.fit(train, val)
        else:
            m.fit(train)
    return models


def print_mae(mae):
    horizons = sorted({h for d in mae.values() for h in d})
    methods = list(mae)
    print("\n== MAE by horizon (pp of capacity; lower better) ==")
    print("  h  " + "".join(f"{m:>12}" for m in methods))
    for h in horizons:
        print(f"{h:>3}  " + "".join(
            f"{mae[m].get(h, float('nan')):>12.2f}" for m in methods))
    if "seasonal" in mae:
        print("\n== ratio to seasonal baseline (<1.0 = model helps) ==")
        print("  h  " + "".join(f"{m:>12}" for m in methods if m != "seasonal"))
        for h in horizons:
            base = mae["seasonal"].get(h)
            cells = ""
            for m in methods:
                if m == "seasonal":
                    continue
                v = mae[m].get(h)
                cells += f"{(v/base):>12.2f}" if base and v is not None else f"{'-':>12}"
            print(f"{h:>3}  " + cells)


def print_rec_band(rec, band):
    print("\n== recommendation (argmin over the 6h window) ==")
    print(f"{'method':>12} {'windows':>8} {'hit_rate':>9} {'avg_regret':>11}")
    for m in rec:
        r = rec[m]
        print(f"{m:>12} {r['windows']:>8} {r['hit_rate']:>9.3f} {r['avg_regret']:>11.2f}")
    print("\n== busy bands ==")
    print(f"{'method':>12} {'accuracy':>9} {'macro_f1':>9}")
    for m in band:
        print(f"{m:>12} {band[m]['accuracy']:>9.3f} {band[m]['macro_f1']:>9.3f}")


def save_tables(out, mae, rec, band):
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"method": m, "horizon": h, "mae": v}
            for m, d in mae.items() for h, v in d.items()]
    pd.DataFrame(rows).to_csv(out / "mae_by_horizon.csv", index=False)
    pd.DataFrame([{"method": m, **r} for m, r in rec.items()]).to_csv(
        out / "recommendation.csv", index=False)
    pd.DataFrame([{"method": m, **b} for m, b in band.items()]).to_csv(
        out / "bands.csv", index=False)


def plot_mae(out, mae):
    plt.figure(figsize=(7, 4.5))
    for m, d in mae.items():
        hs = sorted(d)
        plt.plot(hs, [d[h] for h in hs], marker="o", label=m)
    plt.xlabel("horizon (hours ahead)"); plt.ylabel("MAE (pp of capacity)")
    plt.title("MAE vs forecast horizon"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out / "mae_vs_horizon.png", dpi=120)
    plt.close()


def ablations(train, val, out):
    """Drop each feature group from LightGBM; report MAE delta vs full."""
    full = A.LightGBMAcrossAreas(GROUPS).fit(train, val)
    base = A.mae_by_horizon(val, full.predict(val))
    rows = [{"config": "full", "dropped": "-", "horizon": h, "mae": v,
             "delta_vs_full": 0.0} for h, v in base.items()]
    print("\n== LightGBM ablations (MAE delta vs full; + = group helps) ==")
    print(f"{'dropped group':>16}  " + "".join(f"h{h:<5}" for h in sorted(base)))
    for drop in GROUPS:
        kept = tuple(g for g in GROUPS if g != drop)
        try:
            mae = A.mae_by_horizon(val, A.LightGBMAcrossAreas(kept).fit(train, val).predict(val))
        except Exception as e:
            print(f"  {drop}: failed ({e})"); continue
        deltas = {h: mae[h] - base.get(h, float("nan")) for h in mae}
        rows += [{"config": f"drop_{drop}", "dropped": drop, "horizon": h,
                  "mae": mae[h], "delta_vs_full": deltas[h]} for h in mae]
        print(f"{('drop '+drop):>16}  " +
              "".join(f"{deltas[h]:+5.1f} " for h in sorted(deltas)))
    pd.DataFrame(rows).to_csv(out / "ablation_lgbm.csv", index=False)


def tag_finals(df):
    return df.assign(_period=df["is_finals"].map({1: "finals"}).fillna("regular"))


def run_dev(args):
    df = A.load_dataset(args.data)
    if df.empty:
        print(f"{args.data} has 0 labeled rows — accrue more data, or smoke-test "
              f"with:  make_synthetic.py then --data data/dataset_synth.csv")
        return 0
    train, val = A.time_split(df, args.val_days)
    if train.empty or val.empty:
        print(f"not enough span to split (train={len(train)}, val={len(val)}); "
              f"evaluating on all rows instead.")
        train = val = df
    print(f"rows: {len(df)}  train={len(train)}  val={len(val)}  "
          f"areas={df['location_id'].nunique()}")
    models = fit_all(build_models(GROUPS), train, val)
    mae, rec, band = evaluate(models, val)
    print_mae(mae); print_rec_band(rec, band)
    out = DIR / args.out
    save_tables(out, mae, rec, band); plot_mae(out, mae)
    ablations(train, val, out)
    print(f"\nresults + plot written to {out}/")
    if args.save_models:
        mdir = DIR / args.save_models
        mdir.mkdir(parents=True, exist_ok=True)
        frozen = fit_all(build_models(GROUPS), df, None)  # refit on ALL rows
        joblib.dump({"models": frozen, "groups": GROUPS}, mdir / "frozen.joblib")
        print(f"FROZEN models (fit on all {len(df)} rows) -> {mdir}/frozen.joblib")
    return 0


def run_test(args):
    bundle = joblib.load(DIR / args.load_models / "frozen.joblib")
    models = bundle["models"]
    test = A.load_dataset(args.test_csv)
    if test.empty:
        print("test set has 0 labeled rows."); return 1
    for period, g in tag_finals(test).groupby("_period"):
        print(f"\n######## {period.upper()} WEEK  ({len(g)} rows) ########")
        mae, rec, band = evaluate(models, g)
        print_mae(mae); print_rec_band(rec, band)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--val-days", type=float, default=7.0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--save-models", default=None)
    ap.add_argument("--load-models", default=None)
    ap.add_argument("--test-csv", default=None)
    args = ap.parse_args()
    if args.load_models and args.test_csv:
        return run_test(args)
    return run_dev(args)


if __name__ == "__main__":
    import sys
    sys.exit(main())
