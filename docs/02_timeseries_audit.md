# Track 2 Spec: Time-Series Continuity, Change-Points & External Forecasting

## 1. Target KPI Cadence & Missing-Date Handling
- Upstream mart: `mart_daily_kpis` (`2016-10-01` to `2018-08-31`, daily cadence).
- Missing dates reindexed to a continuous daily calendar: volume fields (`orders_count`, `gmv_brl`) filled with `0`; rate/weather fields linearly interpolated; FRED monthly series forward-filled cleanly.

## 2. Candidate Structural Break Windows
- **Black Friday Surges:** Late November 2016 & November 24, 2017.
- **May 2018 Brazil Truckers' Strike:** May 21–31, 2018 (sharp jump in `late_delivery_rate` and `one_star_rate`).

## 3. PoC Methods (`src/diagnostics/timeseries_forecast.py`)
1. `ruptures` PELT (`model="rbf"`) on standardized 7-day rolling `late_delivery_rate` & `one_star_rate`.
2. `statsmodels` STL (`period=7, robust=True`) anomaly detection flagging days with `|z_resid| >= 2.5`.
3. Holdout external-regressor Ridge forecast comparing Lag-Only vs. Lag + Weather + Holidays + Strike + FRED Macro.

## 4. Full-Solution Expansion Checklist
- [ ] Upgrade forecast baseline to SARIMAX + LightGBM with rolling time-series CV.
- [ ] Quantify variance explained separately by weather, holidays, and FRED macro signals.
- [ ] Write 1-page analytical memo (`memos/m2_timeseries_forecast.md`).
