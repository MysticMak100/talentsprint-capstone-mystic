"""Tab 2: M2 ruptures PELT Change-Points, STL Anomalies & External Forecast (Track 2)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common.schema import FindingRecord


def render(details: dict, finding: FindingRecord | None) -> None:
    st.subheader("M2: Structural Breaks, STL Anomalies & Weather/Holiday/Macro Forecast")
    if finding:
        st.info(f"**Verified Finding (`{finding.module}`):** {finding.business_takeaway}")

    ts_df = pd.DataFrame(details.get("daily_series", []))
    fc_df = pd.DataFrame(details.get("forecast_holdout", []))
    if ts_df.empty:
        st.warning("M2 detail payload missing.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PELT Change-Points", f"{len(details.get('changepoint_dates', []))}")
    c2.metric("STL Anomalies (|z| >= 2.5)", f"{details.get('n_anomalies', 0)}")
    c3.metric("Anomalies on External Shocks", f"{details.get('external_overlap_pct', 0):.0f}%")
    c4.metric(
        "Holdout RMSE (Ext vs Base)",
        f"{details.get('rmse_external', 0):.4f}",
        f"{-details.get('rmse_improvement_pct', 0):+.1f}% err",
        delta_color="inverse",
    )

    cps = details.get("changepoint_dates", [])
    trimmed = details.get("trimmed_sparse_days", 0)
    if cps or trimmed:
        st.caption(
            f"Detected break dates: `{', '.join(cps) if cps else 'none'}`"
            + (f" | Trimmed **{trimmed}** sparse warm-up/tail day(s) (<15 orders)." if trimmed else "")
        )

    # Timeline with PELT vertical lines & STL anomalies
    fig = go.Figure()
    fig.add_scatter(x=ts_df["order_date"], y=ts_df["one_star_rate"] * 100, mode="lines", name="Daily 1-Star Rate (%)", line=dict(color="#1a73e8", width=1.4), opacity=0.75)
    fig.add_scatter(x=ts_df["order_date"], y=ts_df["stl_trend"] * 100, mode="lines", name="STL Trend (%)", line=dict(color="#0d47a1", width=2.4))
    anom = ts_df[ts_df["is_anomaly"] == 1]
    fig.add_scatter(x=anom["order_date"], y=anom["one_star_rate"] * 100, mode="markers", name="STL Anomaly", marker=dict(color="#ea4335", size=8, symbol="diamond"))
    for cp in cps[:8]:
        fig.add_vline(x=cp, line_dash="dash", line_color="#fbbc04", line_width=1.5)
    fig.update_layout(title="Daily 1-Star Review Rate with STL Trend, Anomalies & PELT Change-Points (Dashed)", yaxis_title="1-Star Rate (%)", height=370)
    st.plotly_chart(fig, width="stretch")

    col_l, col_r = st.columns([2, 1])
    with col_l:
        if not fc_df.empty:
            fig2 = go.Figure()
            fig2.add_scatter(x=fc_df["order_date"], y=fc_df["late_delivery_rate"] * 100, name="Actual Late Rate (%)", line=dict(color="#202124", width=2))
            fig2.add_scatter(x=fc_df["order_date"], y=fc_df["pred_baseline"] * 100, name="Baseline Lag-Only Forecast", line=dict(color="#9aa0a6", dash="dot"))
            fig2.add_scatter(x=fc_df["order_date"], y=fc_df["pred_external"] * 100, name="Context-Aware Forecast (Weather + 3d Rain + Holidays)", line=dict(color="#34a853", width=2))
            fig2.update_layout(title="Out-of-Time Holdout Forecast (Last 20% of Days)", yaxis_title="Late Delivery Rate (%)", height=340)
            st.plotly_chart(fig2, width="stretch")

    with col_r:
        ols_info = details.get("exploratory_driver_ols", {})
        coefs = ols_info.get("coefficients", {})
        st.markdown("#### Exploratory External Drivers")
        st.caption(
            f"In-sample OLS `R² = {ols_info.get('r_squared', 0)*100:.1f}%` (diagnostic only — "
            "forecast accuracy is judged on the unseen holdout plot on the left)."
        )
        if coefs:
            coef_df = pd.DataFrame(
                [{"Regressor": k, "OLS Coef (late_rate)": v} for k, v in coefs.items()]
            )
            st.dataframe(coef_df, width="stretch", height=250)

    if "avg_rolling_3day_rain_mm" in ts_df.columns:
        with st.expander("View Daily vs. 3-Day Rolling Rainfall (All 27 States Average)"):
            fig_r = go.Figure()
            fig_r.add_bar(x=ts_df["order_date"], y=ts_df["avg_precip_mm"], name="Daily Buyer Precip (mm)", marker_color="#90caf9")
            fig_r.add_scatter(x=ts_df["order_date"], y=ts_df["avg_rolling_3day_rain_mm"], name="3-Day Rolling Rain (mm)", line=dict(color="#1565c0", width=2))
            fig_r.update_layout(title="National Daily & 3-Day Cumulative Rainfall (mm)", yaxis_title="mm", height=280)
            st.plotly_chart(fig_r, width="stretch")
