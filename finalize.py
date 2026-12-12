#!/usr/bin/env python3
"""ARC Forecast — produce the final report tables + figures from frozen models.

Loads models/frozen.joblib, evaluates on data/dataset_test.csv split into
regular vs finals week, writes results/final_*.csv and results/mae_*.png, and
prints a compact summary. Needs the .venv.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import joblib
import arcmodels as A

DIR = Path(__file__).resolve().parent
OUT = DIR / "results"


def eval_split(models, df):
    mae = {m.name: A.mae_by_horizon(df, m.predict(df)) for m in models}
    rec = {m.name: A.recommendation_metrics(df, m.predict(df)) for m in models}
    band = {m.name: A.band_metrics(df["y_occ_pp"].to_numpy(), m.predict(df))
            for m in models}
    return mae, rec, band


def main():
    OUT.mkdir(exist_ok=True)
    models = joblib.load(DIR / "models" / "frozen.joblib")["models"]
    test = A.load_dataset("data/dataset_test.csv")
    test["period"] = test["is_finals"].map({1: "finals"}).fillna("regular")

    mae_rows, rec_rows, band_rows = [], [], []
    plt.figure(figsize=(9, 4))
    for i, period in enumerate(["regular", "finals"], 1):
        g = test[test["period"] == period]
        mae, rec, band = eval_split(models, g)
        base = mae["seasonal"]
        for name, d in mae.items():
            for h, v in d.items():
                mae_rows.append({"period": period, "method": name, "horizon": h,
                                 "mae_pp": round(v, 2),
                                 "ratio_vs_seasonal": round(v / base[h], 2)
                                 if base.get(h) else None})
        for name, r in rec.items():
            rec_rows.append({"period": period, "method": name, **r})
        for name, b in band.items():
            band_rows.append({"period": period, "method": name, **b})

        ax = plt.subplot(1, 2, i)
        for name, d in mae.items():
            hs = sorted(d)
            ax.plot(hs, [d[h] for h in hs], marker="o", label=name)
        ax.set_title(f"{period} week  (n={len(g)})")
        ax.set_xlabel("horizon (h ahead)")
        ax.set_ylabel("MAE (pp of capacity)")
        ax.grid(alpha=0.3)
        if i == 1:
            ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "mae_vs_horizon_test.png", dpi=130)
    plt.close()

    pd.DataFrame(mae_rows).to_csv(OUT / "final_mae.csv", index=False)
    pd.DataFrame(rec_rows).to_csv(OUT / "final_recommendation.csv", index=False)
    pd.DataFrame(band_rows).to_csv(OUT / "final_bands.csv", index=False)

    md = pd.DataFrame(mae_rows)
    print("== MAE @ 2h horizon (the proj.md target horizon) ==")
    h2 = md[md["horizon"] == 2].pivot(index="method", columns="period",
                                      values="mae_pp")
    print(h2.to_string())
    print("\n== ratio vs seasonal @2h (<=0.85 would meet the 15% target) ==")
    r2 = md[md["horizon"] == 2].pivot(index="method", columns="period",
                                      values="ratio_vs_seasonal")
    print(r2.to_string())
    print("\nwrote results/final_mae.csv, final_recommendation.csv, "
          "final_bands.csv, mae_vs_horizon_test.png")


if __name__ == "__main__":
    main()
