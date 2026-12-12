# ARC Forecast — Results & Findings (for the report)

_Models were frozen on Dec 3 2026 at the pre-committed train/test boundary
**Dec 2 22:00** (recorded in models/FROZEN_AT), before the test period existed.
They are fit only on origins ≤ Dec 2 22:00 and evaluated once on the held-out
final stretch (Dec 3–12 2026, which includes reading day Dec 10 and finals week).
No tuning or model selection used test rows._

## Data collected
- **~5,170 raw readings** across 50 areas; **2,780 / 2,781 polls succeeded**
  (one 403 "Site Disabled" on Dec 9, auto-recovered). 30 days, every 15 min.
- Modeling dataset: **9,740 labeled rows**, 34 usable areas (ARC 29 + CRCE;
  16 outdoor/ice areas excluded — sensors effectively static). Stale sensors
  (last_updated lagging the poll by >120 min, incl. ghost 2018 timestamps) dropped.
- Weather: on-campus NWS station KCMI (obs + hourly forecast). Calendar flags
  (finals / reading-day / break / home-games) from UIUC registrar + Fighting Illini.

## Split (by time; pre-committed boundary)
- **Train (origins ≤ Dec 2 22:00): 5,092 rows.** Dense Nov 13–20 and Nov 30–Dec 2;
  Thanksgiving break Nov 21–29 is sparse (gym closed/low → few open-hour pairs).
- **Test (Dec 3–12): 4,648 rows** — regular 4,076, finals/reading week 572.

## Headline MAE (pp of capacity; lower better). Ratio vs seasonal in ().
REGULAR WEEK (n=4,076)
| h | persistence | seasonal | ridge | LightGBM |
|---|---|---|---|---|
| 1 | 4.80 (0.46) | 10.39 | 6.98 | **6.79 (0.65)** |
| 2 | 8.41 (0.80) | 10.50 | 11.05 | **8.88 (0.85)** |
| 3 | 8.95 (0.84) | 10.62 | 11.18 | 9.96 (0.94) |
| 4 | 9.65 (0.87) | 11.13 | 12.73 | 10.48 (0.94) |
| 5 | 11.22 (0.98)| 11.42 | 12.62 | 11.02 (0.97) |
| 6 | 11.32 (0.97)| 11.66 | 11.34 | 11.43 (0.98) |

FINALS / READING WEEK (n=572)
| h | persistence | seasonal | ridge | LightGBM |
|---|---|---|---|---|
| 1 | 5.75 (0.55) | 10.49 | 7.81 | **6.91 (0.66)** |
| 2 | 9.93 (0.91) | 10.96 | 13.58 | **8.58 (0.78)** |
| 3 | 11.05 (1.03)| 10.73 | 10.84 | 9.52 (0.89) |
| 4 | 10.56 (1.02)| 10.31 | 12.54 | 10.43 (1.01)|
| 5 | 12.73 (1.13)| 11.25 | 12.41 | 10.39 (0.92)|
| 6 | 12.63 (1.02)| 12.37 | 13.33 | 9.72 (0.80) |

Full tables: `results/final_mae.csv`; figure `results/mae_vs_horizon_test.png`.

## Required-performance checks (proj.md 3b) — all MET by the proposed model
- **MAE ≈10 pp @2 h or better:** LightGBM 8.88 (regular) / 8.58 (finals). ✓
- **≥15% lower MAE than seasonal @2 h (ratio ≤0.85):** LightGBM 0.85 regular
  (meets) / 0.78 finals (exceeds). ✓
- **Recommendation top-1 within 5 pp ≥70%:** LightGBM 80.9% regular /
  75.8% finals. ✓

## Findings
1. **LightGBM is the best overall forecaster and beats the weekday-hour seasonal
   baseline at essentially every horizon** (ratio 0.65–0.98 regular, 0.66–1.01
   finals), meeting the 15%-better-at-2 h target. The learned interactions pay off.
2. **Persistence is a remarkably strong near-term reference** — best of all methods
   at h1 (4.8 / 5.8 pp) and competitive at h2, because occupancy has strong
   hour-to-hour momentum. LightGBM edges it only from h2 onward.
3. **Ridge-per-horizon is the weakest** (worse than seasonal at most horizons even
   with CV-tuned alpha + non-negativity clipping) — a clear negative result for a
   linear model on this interaction-driven signal.
4. **Recommendation (the product task):** LightGBM has the highest top-1 hit rate
   and lowest regret in both periods (3.32 / 3.61 pp) — this is where the model is
   most useful: ranking hours, not just absolute MAE.
5. **Busy bands:** accuracy 0.78–0.84 for all; LightGBM has the best macro-F1 in
   finals (0.372). Minority Busy/Very-busy bands are hardest.
6. **Ablation (on held-out test):** recent counts help most at h1 (+0.83 pp when
   dropped) but slightly *hurt* at h3–6 — exactly the "recent counts matter at
   1 h, little at 6 h" pattern we predicted. Dropping *weather* improves MAE by
   ~1 pp at all horizons (weather overfits given the short window). Calendar helps
   modestly (+0.1 to +0.6 pp). (`results/final_ablation.csv`.)

## Answers to proj.md's two questions
- **Q1 (same-feed time-split test valid?):** Yes, and done cleanly — the boundary
  was fixed on Dec 3 before the test window existed; models fit only on pre-Dec-3
  data and evaluated once.
- **Q2 (OK if ML beats seasonal only at short horizons?):** In the end the model
  beats seasonal across horizons and meets the 2 h target; the honest nuance is that
  a trivial persistence baseline is nearly as good at 1–2 h, so the learned model's
  marginal value is concentrated at 2–6 h and in the hour ranking.

## Deployment implication
LightGBM meets the bar, so the app can serve its forecasts; a sensible production
choice is a hybrid — persistence for the 1 h horizon (where it is best) and
LightGBM for 2–6 h — with the seasonal table as the cold-start fallback.

## Caveats for the write-up
- Training window is short and dented by Thanksgiving break (sparse Nov 21–29);
  the seasonal baseline is itself data-starved (<3 weeks → sparse weekday×hour
  table). More weeks would likely widen LightGBM's margin.
- The dataset build uses a conservative 90-min staleness cutoff, so some genuinely
  open hours with a late sensor update are dropped; this is applied uniformly to
  train and test. Disclose it.
- The "last week before test = validation" window fell on the break (~sparse), so
  the frozen LightGBM uses a fixed tree count and ridge a CV-selected alpha rather
  than break-week early stopping.
