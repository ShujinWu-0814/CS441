# ARC Forecast — Picking the Least-Crowded Hour at the Gym

CS 441 (FA26) final project. Forecasts per-area occupancy at the UIUC ARC and
CRCE gyms up to six hours ahead, so a student can pick the least-crowded hour in
their free window. Predicts occupancy as a percentage of capacity per horizon,
derives a busy band, and recommends the best hour (argmin over the window).

## Results (held-out test, Dec 3–12, 2026)

Models were frozen on Dec 3 at the pre-committed train/test boundary (Dec 2 22:00),
before any test data existed, and evaluated once. The proposed **LightGBM** meets
all three target metrics:

| metric (2-hour horizon)            | target     | LightGBM (regular / finals) |
|------------------------------------|------------|------------------------------|
| MAE (pp of capacity)               | ≤ ~10      | 8.9 / 8.6                    |
| MAE ratio vs. weekday-hour baseline| ≤ 0.85     | 0.85 / 0.78                  |
| recommendation top-1 hit rate      | ≥ 0.70     | 0.81 / 0.76                  |

Persistence is the strongest method at the 1-hour horizon; LightGBM leads from
2 h out. Full numbers and interpretation in [`FINDINGS.md`](FINDINGS.md); tables
and the MAE-vs-horizon figure in [`results/`](results/).

## Pipeline

| stage | script |
|-------|--------|
| Collect live occupancy (15-min cron) | `collect.py` → SQLite `data/arc.db` |
| Collect NWS weather (hourly cron)    | `weather.py` |
| Historical backfill (one-off)        | `fetch_history.py` |
| Academic/athletics calendar          | `build_calendar.py` → `data/calendar.csv` |
| Build modeling dataset               | `build_dataset.py` → `data/dataset.csv` |
| Models + metrics library             | `arcmodels.py` |
| Train / validate / ablate / freeze / test | `train_eval.py` |
| Final report tables + figures        | `finalize.py` → `results/` |
| Collection health / watchdog         | `health.py`, `watchdog.py` |

Data source: UIUC Campus Rec's public live-occupancy JSON feed
(Connect2Concepts / GoBoard) and the NWS API (station KCMI). The collected
dataset is published separately on Hugging Face (see the report's data link).

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3 build_dataset.py                 # rebuild data/dataset.csv from arc.db
.venv/bin/python train_eval.py --data data/dataset_train.csv --save-models models
.venv/bin/python finalize.py             # writes results/
```

## Method summary

Two non-ML references (persistence; seasonal weekday-hour mean), one linear ML
baseline (ridge per horizon, CV-selected alpha), and the proposed model: a single
LightGBM over all areas with area ID as a categorical feature and horizon as an
input. Features: recent-count lags (1/2/3 h, same-hour-yesterday, same-hour-last-
week), hour/weekday/week-of-semester, finals/reading-day/break/home-game flags,
NWS temperature and precipitation, capacity. All splits are by time; all forecasts
are clipped to be non-negative.
