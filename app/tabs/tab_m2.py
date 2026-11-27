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
    c4.metric("Holdout RMSE (Ext vs Base)", f"{details.get('rmse_external', 0):.4f}", f"{-details.get('rmse_improvement_pct', 0):+.1f}% err")

    # Timeline with PELT vertical lines, STL anomalies, & strike/rain shading
    fig = go.Figure()
    fig.add_scatter(x=ts_df["order_date"], y=ts_df["one_star_rate"] * 100, mode="lines", name="Daily 1-Star Rate (%)", line=dict(color="#1a73e8", width=1.4), opacity=0.75)
    fig.add_scatter(x=ts_df["order_date"], y=ts_df["stl_trend"] * 100, mode="lines", name="STL Trend (%)", line=dict(color="#0d47a1", width=2.4))
    anom = ts_df[ts_df["is_anomaly"] == 1]
    fig.add_scatter(x=anom["order_date"], y=anom["one_star_rate"] * 100, mode="markers", name="STL Anomaly", marker=dict(color="#ea4335", size=8, symbol="diamond"))
    for cp in details.get("changepoint_dates", [])[:6]:
        fig.add_vline(x=cp, line_dash="dash", line_color="#fbbc04", line_width=1.5)
    fig.update_layout(title="Daily 1-Star Review Rate with STL Trend, Anomalies & PELT Change-Points (Dashed)", yaxis_title="1-Star Rate (%)", height=370)
    st.plotly_chart(fig, width="stretch")

    # Holdout Forecast Comparison
    if not fc_df.empty:
        fig2 = go.Figure()
        fig2.add_scatter(x=fc_df["order_date"], y=fc_df["late_delivery_rate"] * 100, name="Actual Late Rate (%)", line=dict(color="#202124", width=2))
        fig2.add_scatter(x=fc_df["order_date"], y=fc_df["pred_baseline"] * 100, name="Baseline Lag-Only Forecast", line=dict(color="#9aa0a6", dash="dot"))
        fig2.add_scatter(x=fc_df["order_date"], y=fc_df["pred_external"] * 100, name="Context-Aware Forecast (Weather+Holiday+FRED)", line=dict(color="#34a853", width=2))
        fig2.update_layout(title="Holdout Forecast: Lag-Only vs. External-Signal Regressors", yaxis_title="Late Delivery Rate (%)", height=340)
        st.plotly_chart(fig2, width="stretch")
