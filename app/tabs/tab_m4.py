"""Tab 4: M4 Causal DAG, Naive vs. PSM/DiD, ETA=0 RDD & DoWhy Refuters (Track 4)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.dag_viz import build_discovered_dag_figure, build_domain_dag_figure
from src.common.config import DAG_IMAGE_PATH
from src.common.schema import FindingRecord


def render(
    details: dict,
    f_psm: FindingRecord | None,
    f_rdd: FindingRecord | None,
    f_did: FindingRecord | None = None,
) -> None:
    st.subheader("M4: Causal Identification — DAG, PSM, Strike DiD, ETA=0 RDD & DoWhy Refuters")
    st.caption(
        "In plain English: Separates true cause-and-effect from coincidence by matching identical late and on-time orders, "
        "checking the May 2018 strike and delivery-date cutoff, and running fake-label sanity tests."
    )
    if f_psm:
        st.info(f"**Causal PSM & DoWhy (`{f_psm.module}`):** {f_psm.business_takeaway}")
    if f_did:
        st.info(f"**May 2018 Strike DiD (`{f_did.module}`):** {f_did.business_takeaway}")
    if f_rdd:
        st.success(f"**ETA = 0 RDD & Cliff (`{f_rdd.module}`):** {f_rdd.business_takeaway}")

    psm = details.get("psm", {})
    dowhy = details.get("dowhy", {})
    rdd = details.get("rdd_eta_zero", {})
    did = details.get("did_strike", {})
    overlap = psm.get("overlap", {})
    if not psm:
        st.warning("M4 detail payload missing.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Naive Estimate", f"{details.get('naive_estimate', 0)*100:+.1f}pp")
    c2.metric("PSM Causal ATT", f"{psm.get('att', 0)*100:+.1f}pp", f"{psm.get('n_matched_pairs', 0):,} pairs", delta_color="off")
    c3.metric("Max Post-Match SMD", f"{psm.get('max_smd_after', 0):.3f}", f"Before: {psm.get('max_smd_before', 0):.3f}", delta_color="off")
    c4.metric("DoWhy Placebo", "PASS" if dowhy.get("placebo_passed") else "CHECK", f"{dowhy.get('placebo_new_effect', 0)*100:+.2f}pp", delta_color="off")
    c5.metric("Overlap [0.05, 0.95]", f"{overlap.get('pct_overall_in_005_095', 0):.1f}%")

    # Live code-generated interactive Domain DAG + optional exploratory DirectLiNGAM draft DAG
    dag_info = details.get("dag", {})
    st.markdown("#### Interactive Causal DAG (Generated Live from Active Dataset Columns)")
    st.plotly_chart(build_domain_dag_figure(dag_info), width="stretch")
    dropped_ws = dag_info.get("dropped_confounders", [])
    if dropped_ws:
        st.caption(f"Constant/missing confounders automatically excluded on this dataset: `{', '.join(dropped_ws)}`.")

    disc_dag = details.get("discovered_dag", {})
    with st.expander("Exploratory Draft DAG — Auto-Discovered via DirectLiNGAM (Human Must Verify)"):
        st.warning(
            "**Exploratory draft only — NOT used for estimation.** Causal discovery algorithms guess arrow "
            "directions from statistical patterns alone and can occasionally flip or miss arrows on new datasets. "
            "Always review against domain knowledge before trusting an edge."
        )
        st.plotly_chart(build_discovered_dag_figure(disc_dag), width="stretch")
        if disc_dag.get("edges"):
            st.dataframe(pd.DataFrame(disc_dag["edges"]), width="stretch", height=210)

    if DAG_IMAGE_PATH.exists():
        with st.expander("Original static design diagram (docs)", expanded=False):
            st.image(str(DAG_IMAGE_PATH), caption="Static Track 4 design diagram from docs/assets/causal_dag_track4.png.", width="stretch")

    col_l, col_r = st.columns(2)
    with col_l:
        covs = list(psm.get("smd_before", {}).keys())
        before = [psm["smd_before"][k] for k in covs]
        after = [psm["smd_after"][k] for k in covs]
        fig_love = go.Figure()
        fig_love.add_scatter(x=before, y=covs, mode="markers", name="Before Matching", marker=dict(color="#ea4335", size=10))
        fig_love.add_scatter(x=after, y=covs, mode="markers", name="After 1:1 PSM", marker=dict(color="#34a853", size=10, symbol="diamond"))
        fig_love.add_vline(x=0.10, line_dash="dash", line_color="#5f6368", annotation_text="Target SMD < 0.10")
        fig_love.update_layout(title="Covariate Balance Love Plot (SMD)", xaxis_title="Absolute Standardized Mean Difference", height=370)
        st.plotly_chart(fig_love, width="stretch")

    with col_r:
        bins_df = pd.DataFrame(rdd.get("bins", []))
        if not bins_df.empty:
            left = bins_df[bins_df["eta_error_days"] <= 0]
            right = bins_df[bins_df["eta_error_days"] > 0]
            fig_rdd = go.Figure()
            fig_rdd.add_scatter(x=left["eta_error_days"], y=left["one_star_rate"] * 100, mode="lines+markers", name="On-Time (ETA <= 0)", line=dict(color="#1a73e8", width=2.5))
            fig_rdd.add_scatter(x=right["eta_error_days"], y=right["one_star_rate"] * 100, mode="lines+markers", name="Late (ETA > 0)", line=dict(color="#ea4335", width=2.5))
            fig_rdd.add_vline(x=0.5, line_dash="dash", line_color="#202124", annotation_text=f"Day 0 step {rdd.get('rdd_jump', 0)*100:+.1f}pp")
            fig_rdd.update_layout(title="Regression Discontinuity at Promised Delivery Boundary (ETA = 0)", xaxis_title="Actual - Estimated Delivery Days", yaxis_title="1-Star Review Rate (%)", height=370)
            st.plotly_chart(fig_rdd, width="stretch")

    dc = rdd.get("day_cliff", {})
    if dc.get("day_0_rate") is not None and dc.get("day_2_rate") is not None:
        st.caption(
            f"**Day-by-Day 1-Star Rate Near Cutoff:** "
            f"Day 0: `{dc['day_0_rate']*100:.1f}%` → "
            f"Day +1: `{(dc.get('day_1_rate') or 0)*100:.1f}%` → "
            f"Day +2: `{dc['day_2_rate']*100:.1f}%` → "
            f"Day +3: `{(dc.get('day_3_rate') or 0)*100:.1f}%`"
        )

    bw_df = pd.DataFrame(rdd.get("bandwidth_sensitivity", []))
    gm_df = pd.DataFrame(did.get("group_means", []))
    if not bw_df.empty or not gm_df.empty:
        sc1, sc2 = st.columns(2)
        with sc1:
            if not bw_df.empty:
                st.markdown("#### RDD Bandwidth Sensitivity (±5 / ±7 / ±10 Days)")
                st.dataframe(bw_df, width="stretch")
        with sc2:
            if not gm_df.empty:
                st.markdown("#### May 2018 Strike DiD Group Means")
                gm_view = gm_df.copy()
                gm_view["Corridor"] = gm_view["is_strike_exposed_region"].map({1: "Exposed (SE/South)", 0: "Other Regions"})
                gm_view["Period"] = gm_view["is_strike_post_period"].map({1: "Strike Post", 0: "Pre-Strike"})
                st.dataframe(gm_view[["Corridor", "Period", "n", "late_rate", "one_star_rate"]], width="stretch")

    with st.expander("Inspect DOT Graph & DoWhy Refutation Details"):
        st.code(details.get("dag", {}).get("dot", ""), language="dot")
        st.json({"dowhy_refutation": dowhy, "psm_overlap": overlap})
