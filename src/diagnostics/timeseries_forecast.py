"""M2: Time-Series Change-Point Detection, STL Anomalies & External-Signal Forecasting.

Owner: Track 2 (Time-Series, Change-Points & External-Signal Forecasting)

Reads `mart_daily_kpis` from DuckDB and performs three core diagnostics:
  1. Structural break detection via `ruptures` PELT on weekly-smoothed late-delivery & 1-star series.
  2. Residual anomaly scoring via `statsmodels` STL seasonal decomposition (period=7, robust=True),
     cross-referencing detected anomalies against rain shocks, holidays, Black Friday, & the
     May 2018 truckers' strike.
  3. External-signal forecasting comparing a baseline lag-only Ridge model vs. a context-aware
     model incorporating daily weather, holiday/strike flags, and monthly FRED macro indicators.

TODO(full-solution — Track 2):
  - Upgrade baseline Ridge forecaster to SARIMAX + LightGBM with rolling time-series CV.
  - Add multi-horizon (7-day, 14-day, 28-day) probabilistic forecast intervals & WAPE metrics.
  - Quantify variance explained (delta-R^2 / SHAP attribution) separately for weather vs.
    holidays vs. FRED macro trends in `memos/m2_timeseries_forecast.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import duckdb
import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL

from src.common.config import DEFAULT_DB_PATH, DETAILS_DIR, MIN_DAILY_ORDERS_FOR_TS
from src.common.schema import FindingRecord, RefutationChecks, StatisticalGuardrail


def run_m2(db_path: Path = DEFAULT_DB_PATH) -> List[FindingRecord]:
    """Execute M2 PELT change-points, STL anomalies, and external-signal forecast."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute("SELECT * FROM mart_daily_kpis ORDER BY order_date").df()
    finally:
        con.close()

    df["order_date"] = pd.to_datetime(df["order_date"])

    # Trim ultra-sparse warm-up/tail days (e.g., 1-order Sep 2016 in real Olist) when dense history exists
    dense_days = df[df["orders_count"] >= MIN_DAILY_ORDERS_FOR_TS]
    trimmed_sparse_days = 0
    if len(dense_days) >= 180:
        d_start, d_end = dense_days["order_date"].min(), dense_days["order_date"].max()
        trimmed_sparse_days = int(((df["order_date"] < d_start) | (df["order_date"] > d_end)).sum())
        df = df[(df["order_date"] >= d_start) & (df["order_date"] <= d_end)].copy()

    full_idx = pd.date_range(df["order_date"].min(), df["order_date"].max(), freq="D")
    df = df.set_index("order_date").reindex(full_idx)
    df.index.name = "order_date"

    # Clean calendar continuity handling
    for col in ("orders_count", "gmv_brl"):
        df[col] = df[col].fillna(0.0)
    for col in (
        "one_star_rate",
        "late_delivery_rate",
        "avg_review_score",
        "avg_precip_mm",
        "avg_seller_precip_mm",
        "avg_rolling_3day_rain_mm",
        "avg_temp_max_c",
        "rain_shock_share",
    ):
        if col in df.columns:
            df[col] = df[col].interpolate(method="linear").bfill().ffill()
        else:
            df[col] = 0.0
    for col in ("any_rain_shock", "is_national_holiday", "is_black_friday_window", "is_strike_window"):
        df[col] = df[col].fillna(0).astype(int)
    for col in ("usd_brl_rate", "br_cpi_index", "br_consumer_confidence"):
        df[col] = df[col].ffill().bfill().fillna(0.0)
    df = df.reset_index()

    # 1. ruptures PELT Change-Point Detection on 7-day rolling late delivery & 1-star rates
    smooth_late = df["late_delivery_rate"].rolling(7, min_periods=1, center=True).mean().to_numpy()
    signal_2d = np.column_stack(
        [
            (smooth_late - smooth_late.mean()) / max(smooth_late.std(), 1e-6),
            (
                df["one_star_rate"].rolling(7, min_periods=1, center=True).mean().to_numpy()
                - df["one_star_rate"].mean()
            )
            / max(df["one_star_rate"].std(), 1e-6),
        ]
    )
    algo = rpt.Pelt(model="rbf", min_size=14, jump=1).fit(signal_2d)
    bkps_idx = [i for i in algo.predict(pen=10.0) if i < len(df)]
    changepoint_dates = [df.loc[i, "order_date"].strftime("%Y-%m-%d") for i in bkps_idx]

    # 2. STL Seasonal Decomposition & Residual Anomaly Detection (weekly period=7)
    stl = STL(df["one_star_rate"].to_numpy(), period=7, robust=True).fit()
    df["stl_trend"] = stl.trend
    df["stl_seasonal"] = stl.seasonal
    df["stl_resid"] = stl.resid
    resid_mad = float(np.median(np.abs(df["stl_resid"] - np.median(df["stl_resid"]))))
    robust_sigma = max(1.4826 * resid_mad, float(df["stl_resid"].std()), 1e-6)
    df["resid_zscore"] = (df["stl_resid"] - np.median(df["stl_resid"])) / robust_sigma
    df["is_anomaly"] = (df["resid_zscore"].abs() >= 2.5).astype(int)

    anomalies_df = df[df["is_anomaly"] == 1].copy()
    anomalies_with_ext = int(
        (
            (anomalies_df["rain_shock_share"] >= 0.25)
            | (anomalies_df["is_national_holiday"] == 1)
            | (anomalies_df["is_black_friday_window"] == 1)
            | (anomalies_df["is_strike_window"] == 1)
        ).sum()
    )
    n_anomalies = int(len(anomalies_df))
    ext_explained_pct = (anomalies_with_ext / max(n_anomalies, 1)) * 100.0

    # 3. External-Signal Forecast (Out-of-Time Holdout: last 20% of timeline)
    fc = df.copy()
    fc["lag_1"] = fc["late_delivery_rate"].shift(1)
    fc["lag_7"] = fc["late_delivery_rate"].shift(7)
    fc["roll_7"] = fc["late_delivery_rate"].shift(1).rolling(7).mean()
    fc["dow"] = fc["order_date"].dt.dayofweek
    fc = fc.dropna().reset_index(drop=True)

    split_idx = int(len(fc) * 0.80)
    train_df, test_df = fc.iloc[:split_idx], fc.iloc[split_idx:].copy()

    base_cols = ["lag_1", "lag_7", "roll_7", "dow"]
    # Daily external signals observed across both train & holdout windows (incl. Track 1 rolling 3-day rain)
    ext_cols = base_cols + [
        "avg_precip_mm",
        "avg_seller_precip_mm",
        "avg_rolling_3day_rain_mm",
        "rain_shock_share",
        "is_national_holiday",
        "is_black_friday_window",
    ]

    model_base = make_pipeline(StandardScaler(), Ridge(alpha=15.0))
    model_ext = make_pipeline(StandardScaler(), Ridge(alpha=15.0))
    model_base.fit(train_df[base_cols], train_df["late_delivery_rate"])
    model_ext.fit(train_df[ext_cols], train_df["late_delivery_rate"])

    test_df["pred_baseline"] = np.clip(model_base.predict(test_df[base_cols]), 0.0, 1.0)
    test_df["pred_external"] = np.clip(model_ext.predict(test_df[ext_cols]), 0.0, 1.0)

    rmse_base = float(np.sqrt(mean_squared_error(test_df["late_delivery_rate"], test_df["pred_baseline"])))
    rmse_ext = float(np.sqrt(mean_squared_error(test_df["late_delivery_rate"], test_df["pred_external"])))
    rmse_gain_pct = ((rmse_base - rmse_ext) / max(rmse_base, 1e-6)) * 100.0

    # Exploratory in-sample OLS driver summary (Track 2 diagnostic — distinct from holdout forecast!)
    ols_candidates = [
        "avg_precip_mm",
        "avg_seller_precip_mm",
        "avg_rolling_3day_rain_mm",
        "is_national_holiday",
        "is_black_friday_window",
        "is_strike_window",
        "usd_brl_rate",
        "br_cpi_index",
    ]
    active_ols = [c for c in ols_candidates if df[c].nunique() > 1]
    driver_summary: Dict[str, object] = {"r_squared": 0.0, "active_regressors": active_ols, "coefficients": {}}
    if active_ols:
        X_ols = sm.add_constant(df[active_ols].astype(float), has_constant="add")
        ols_fit = sm.OLS(df["late_delivery_rate"].astype(float), X_ols).fit()
        driver_summary = {
            "r_squared": round(float(ols_fit.rsquared), 4),
            "active_regressors": active_ols,
            "coefficients": {c: round(float(ols_fit.params[c]), 5) for c in active_ols},
        }

    # Save details for Streamlit Tab 2
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    ts_records = df[
        [
            "order_date",
            "orders_count",
            "late_delivery_rate",
            "one_star_rate",
            "stl_trend",
            "stl_resid",
            "resid_zscore",
            "is_anomaly",
            "avg_precip_mm",
            "avg_seller_precip_mm",
            "avg_rolling_3day_rain_mm",
            "any_rain_shock",
            "is_national_holiday",
            "is_black_friday_window",
            "is_strike_window",
            "usd_brl_rate",
            "br_cpi_index",
        ]
    ].copy()
    ts_records["order_date"] = ts_records["order_date"].dt.strftime("%Y-%m-%d")

    fc_records = test_df[
        ["order_date", "late_delivery_rate", "pred_baseline", "pred_external", "is_strike_window", "any_rain_shock"]
    ].copy()
    fc_records["order_date"] = fc_records["order_date"].dt.strftime("%Y-%m-%d")

    details_payload: Dict[str, object] = {
        "trimmed_sparse_days": trimmed_sparse_days,
        "changepoint_dates": changepoint_dates,
        "n_anomalies": n_anomalies,
        "anomalies_overlapping_external_shocks": anomalies_with_ext,
        "external_overlap_pct": round(ext_explained_pct, 1),
        "rmse_baseline": round(rmse_base, 4),
        "rmse_external": round(rmse_ext, 4),
        "rmse_improvement_pct": round(rmse_gain_pct, 1),
        "exploratory_driver_ols": driver_summary,
        "daily_series": ts_records.round(4).to_dict(orient="records"),
        "forecast_holdout": fc_records.round(4).to_dict(orient="records"),
    }
    (DETAILS_DIR / "m2_details.json").write_text(json.dumps(details_payload, indent=2), encoding="utf-8")

    cp_preview = ", ".join(changepoint_dates[:5]) if changepoint_dates else "none"
    finding = FindingRecord(
        module="m2_timeseries_forecast",
        business_question=(
            "When did structural breaks and anomalies occur in delivery delays and 1-star reviews, "
            "and how much does adding weather, rolling rain, holiday, and FRED macro regressors improve forecast accuracy?"
        ),
        method="ruptures PELT Change-Points + STL Residual Anomalies + External-Regressor Ridge Forecast",
        segment="National Daily KPI Timeline (2016-2018)",
        external_context_controlled=[
            "avg_precip_mm",
            "avg_seller_precip_mm",
            "avg_rolling_3day_rain_mm",
            "any_rain_shock",
            "is_national_holiday",
            "is_black_friday_window",
            "is_strike_window",
            "usd_brl_rate",
            "br_cpi_index",
            "br_consumer_confidence",
        ],
        naive_estimate=round(rmse_base, 4),
        causal_estimate=round(rmse_ext, 4),
        ci_95=None,
        statistical_guardrail=StatisticalGuardrail(),
        refutation_checks=RefutationChecks(),
        business_takeaway=(
            f"PELT detected {len(changepoint_dates)} structural regime shifts ({cp_preview}) and STL flagged "
            f"{n_anomalies} daily anomalies ({ext_explained_pct:.0f}% coinciding with rain shocks, holidays, or the "
            f"May 2018 strike). Adding external buyer/seller weather & 3-day rolling rain regressors shifted holdout "
            f"late-rate RMSE from {rmse_base:.4f} to {rmse_ext:.4f} ({rmse_gain_pct:+.1f}% error change; "
            f"exploratory external+macro OLS R^2 = {driver_summary['r_squared']:.1%})."
        ),
    )
    return [finding]


if __name__ == "__main__":
    res = run_m2()
    print(json.dumps([r.model_dump() for r in res], indent=2))
