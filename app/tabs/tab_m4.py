"""Tab 4: M4 Causal DAG, Naive vs. PSM/DiD, ETA=0 RDD & DoWhy Refuters (Track 4)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common.schema import FindingRecord


def render(details: dict, f_psm: FindingRecord | None, f_rdd: FindingRecord | None) -> None:
    st.subheader("M4: Causal Identification — DAG, PSM, Strike DiD, ETA=0 RDD & DoWhy Refuters")
    if f_psm:
        st.info(f"**Causal ATE (`{f_psm.module}`):** {f_psm.business_takeaway}")
    if f_rdd:
        st.success(f"**RDD & Strike DiD (`{f_rdd.module}`):** {f_rdd.business_takeaway}")

    psm = details.get("psm", {})
    dowhy = details.get("dowhy", {})
    rdd = details.get("rdd_eta_zero", {})
    did = details.get("did_strike", {})
    if not psm:
        st.warning("M4 detail payload missing.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Naive Estimate", f"{details.get('naive_estimate', 0)*100:+.1f}pp")
    c2.metric("PSM Causal ATT", f"{psm.get('att', 0)*100:+.1f}pp", f"Naive bias: {details.get('naive_overstatement_pct', 0):+.0f}%")
    c3.metric("Max Post-Match SMD", f"{psm.get('max_smd_after', 0):.3f}", f"Before: {psm.get('max_smd_before', 0):.3f}")
    c4.metric("DoWhy Placebo Passed", "PASS" if dowhy.get("placebo_passed") else "CHECK", f"Placebo: {dowhy.get('placebo_new_effect', 0)*100:+.2f}pp")

    col_l, col_r = st.columns(2)
    with col_l:
        # Love Plot (Covariate Balance Before vs. After PSM)
        covs = list(psm.get("smd_before", {}).keys())
        before = [psm["smd_before"][k] for k in covs]
        after = [psm["smd_after"][k] for k in covs]
        fig_love = go.Figure()
        fig_love.add_scatter(x=before, y=covs, mode="markers", name="Before Matching", marker=dict(color="#ea4335", size=10))
        fig_love.add_scatter(x=after, y=covs, mode="markers", name="After 1:1 PSM", marker=dict(color="#34a853", size=10, symbol="diamond"))
        fig_love.add_vline(x=0.10, line_dash="dash", line_color="#5f6368", annotation_text="Balance target SMD < 0.10")
        fig_love.update_layout(title="Covariate Balance Love Plot (SMD)", xaxis_title="Absolute Standardized Mean Difference", height=360)
        st.plotly_chart(fig_love, width="stretch")

    with col_r:
        # RDD Discontinuity Plot around ETA = 0
        bins_df = pd.DataFrame(rdd.get("bins", []))
        if not bins_df.empty:
            left = bins_df[bins_df["eta_error_days"] <= 0]
            right = bins_df[bins_df["eta_error_days"] > 0]
            fig_rdd = go.Figure()
            fig_rdd.add_scatter(x=left["eta_error_days"], y=left["one_star_rate"] * 100, mode="lines+markers", name="On-Time (ETA <= 0)", line=dict(color="#1a73e8", width=2.5))
            fig_rdd.add_scatter(x=right["eta_error_days"], y=right["one_star_rate"] * 100, mode="lines+markers", name="Late (ETA > 0)", line=dict(color="#ea4335", width=2.5))
            fig_rdd.add_vline(x=0.5, line_dash="dash", line_color="#202124", annotation_text=f"RDD Jump {rdd.get('rdd_jump', 0)*100:+.1f}pp")
            fig_rdd.update_layout(title="Regression Discontinuity at Promised Delivery Boundary (ETA = 0)", xaxis_title="Actual - Estimated Delivery Days", yaxis_title="1-Star Review Rate (%)", height=360)
            st.plotly_chart(fig_rdd, width="stretch")

    with st.expander("Inspect Documented Domain Causal DAG & DiD / DoWhy Refutation Details"):
        st.code(details.get("dag", {}).get("dot", ""), language="dot")
        st.json({"dowhy_refutation": dowhy, "did_strike_may_2018": did})
