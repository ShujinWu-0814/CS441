"""ARC Forecast — modeling library.

Feature spec, the four forecasters (persistence, seasonal-naive, ridge-per-
horizon, LightGBM-across-areas), and the proj.md evaluation metrics (MAE per
horizon in pp of capacity, recommendation top-1 hit-rate + regret, busy-band
accuracy + macro-F1). Imported by train_eval.py; needs the .venv (pandas,
scikit-learn, lightgbm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---- feature spec --------------------------------------------------------
RECENT_COUNT = ["occ_now", "lag1", "lag2", "lag3", "yday", "lweek"]
WEATHER = ["temp_c", "precip_mm"]
CALENDAR = ["is_break", "is_reading_day", "is_finals", "home_game"]
ALWAYS = ["hour", "weekday", "week_of_sem", "capacity", "horizon"]
CAT = ["location_id"]          # categorical for LightGBM / one-hot for ridge

FEATURE_GROUPS = {"recent_count": RECENT_COUNT, "weather": WEATHER,
                  "calendar": CALENDAR}

# busy bands by occupancy (pp of capacity); upper edges, last is open-ended
BAND_EDGES = [30, 55, 80]
BAND_NAMES = ["Not busy", "A little busy", "Busy", "Very busy"]
HIT_TOL_PP = 5.0               # recommendation counts as hit within 5pp


def all_features(groups=("recent_count", "weather", "calendar")):
    feats = list(ALWAYS) + list(CAT)
    for g in groups:
        feats += FEATURE_GROUPS[g]
    return feats


# ---- data ----------------------------------------------------------------
def load_dataset(path):
    """Load a dataset.csv (from build_dataset.py) into a tidy DataFrame."""
    df = pd.read_csv(path)
    df = df[df["y_occ_pp"].notna()].copy()
    df["origin_time"] = pd.to_datetime(df["origin_time"])
    tgt = df["origin_time"] + pd.to_timedelta(df["horizon"], unit="h")
    df["tgt_weekday"] = tgt.dt.weekday
    df["tgt_hour"] = tgt.dt.hour
    df["location_id"] = df["location_id"].astype("category")
    for c in RECENT_COUNT + WEATHER + ALWAYS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CALENDAR:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    return df


def time_split(df, val_days=7.0):
    """Split by origin time: last `val_days` of origins -> validation."""
    if df.empty:
        return df, df
    cutoff = df["origin_time"].max() - pd.Timedelta(days=val_days)
    return df[df["origin_time"] <= cutoff].copy(), df[df["origin_time"] > cutoff].copy()


# ---- bands + metrics -----------------------------------------------------
def to_band(occ):
    occ = np.asarray(occ, dtype=float)
    idx = np.zeros(len(occ), dtype=int)
    for e in BAND_EDGES:
        idx += (occ >= e).astype(int)
    return idx


def mae_by_horizon(df, yhat):
    out = {}
    d = df.assign(_e=np.abs(df["y_occ_pp"].to_numpy() - np.asarray(yhat)))
    for h, g in d.groupby("horizon"):
        out[int(h)] = float(g["_e"].mean())
    return out


def band_metrics(y, yhat):
    from sklearn.metrics import accuracy_score, f1_score
    yb, pb = to_band(y), to_band(yhat)
    labels = list(range(len(BAND_NAMES)))
    return {"accuracy": float(accuracy_score(yb, pb)),
            "macro_f1": float(f1_score(yb, pb, labels=labels,
                                       average="macro", zero_division=0))}


def recommendation_metrics(df, yhat):
    """Per (area, origin) window over its horizons: pick argmin predicted occ,
    compare to the true least-crowded horizon. Returns top-1 hit rate (within
    HIT_TOL_PP) and average regret (pp above the true best)."""
    d = df.assign(_yhat=np.asarray(yhat))
    hits, regrets = [], []
    for _, g in d.groupby(["location_id", "origin_time"], observed=True):
        if len(g) < 2:
            continue
        chosen = g.loc[g["_yhat"].idxmin()]
        true_best = g["y_occ_pp"].min()
        regret = float(chosen["y_occ_pp"] - true_best)
        regrets.append(regret)
        hits.append(regret <= HIT_TOL_PP)
    if not regrets:
        return {"windows": 0, "hit_rate": float("nan"), "avg_regret": float("nan")}
    return {"windows": len(regrets), "hit_rate": float(np.mean(hits)),
            "avg_regret": float(np.mean(regrets))}


# ---- models --------------------------------------------------------------
def _clip(a):
    """Occupancy is a fraction of capacity in pp: it cannot be negative."""
    return np.clip(np.asarray(a, dtype=float), 0.0, None)


class Persistence:
    """y_hat(H+h) = occupancy now."""
    name = "persistence"

    def fit(self, train):
        return self

    def predict(self, df):
        return _clip(df["occ_now"].to_numpy(dtype=float))


class SeasonalNaive:
    """y_hat = mean train occupancy for (area, target weekday, target hour)."""
    name = "seasonal"

    def fit(self, train):
        self.global_mean = float(train["y_occ_pp"].mean()) if len(train) else 0.0
        self.table = (train.groupby(["location_id", "tgt_weekday", "tgt_hour"],
                                    observed=True)["y_occ_pp"].mean().to_dict())
        return self

    def predict(self, df):
        keys = zip(df["location_id"], df["tgt_weekday"], df["tgt_hour"])
        return _clip([self.table.get(k, self.global_mean) for k in keys])


class RidgePerHorizon:
    """One ridge model per horizon on the 3c features (one-hot time/area)."""
    name = "ridge"

    # alpha chosen per-horizon by cross-validation on the TRAINING set only
    ALPHAS = (1.0, 10.0, 50.0, 100.0, 300.0, 1000.0)

    def __init__(self, groups, alpha=None):
        self.groups = groups
        self.alpha = alpha            # None => RidgeCV picks from ALPHAS
        self.models = {}

    def _pipe(self):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge, RidgeCV
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        num = [c for c in all_features(self.groups)
               if c not in (["hour", "weekday", "horizon"] + CAT)]
        cat = ["hour", "weekday"] + CAT
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ])
        reg = (Ridge(alpha=self.alpha) if self.alpha is not None
               else RidgeCV(alphas=self.ALPHAS))
        return Pipeline([("pre", pre), ("reg", reg)])

    def fit(self, train):
        for h, g in train.groupby("horizon"):
            m = self._pipe()
            m.fit(g, g["y_occ_pp"])
            self.models[int(h)] = m
        return self

    def predict(self, df):
        out = np.full(len(df), np.nan)
        for h, idx in df.groupby("horizon").groups.items():
            m = self.models.get(int(h))
            if m is not None:
                out[df.index.get_indexer(idx)] = m.predict(df.loc[idx])
        # fallback for unseen horizons: persistence
        nan = np.isnan(out)
        out[nan] = df["occ_now"].to_numpy(dtype=float)[nan]
        return _clip(out)


class LightGBMAcrossAreas:
    """Single LightGBM over all areas & horizons; area categorical, horizon a
    feature — trees capture the weekday x hour x finals / count x time-of-day
    interactions proj.md cares about."""
    name = "lightgbm"

    def __init__(self, groups, **params):
        self.groups = groups
        self.params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31,
                           min_child_samples=20, subsample=0.8,
                           colsample_bytree=0.8, verbosity=-1)
        self.params.update(params)

    def _X(self, df):
        X = df[all_features(self.groups)].copy()
        X["location_id"] = X["location_id"].astype("category")
        return X

    def fit(self, train, val=None):
        import warnings
        import lightgbm as lgb
        m = lgb.LGBMRegressor(**self.params)
        kw = {}
        if val is not None and len(val):
            m.set_params(n_estimators=2000)
            kw = dict(eval_set=[(self._X(val), val["y_occ_pp"])],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(0)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # quiet LGBM API deprecation noise
            m.fit(self._X(train), train["y_occ_pp"],
                  categorical_feature=CAT, **kw)
        self.model = m
        return self

    def predict(self, df):
        return _clip(self.model.predict(self._X(df)))
