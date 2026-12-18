"""Tab 1: M1 KPI Tree, Operational Diagnostics & Exact Segment Mix-Shift Decomposition (Track 1)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common.schema import FindingRecord


def render(details: dict, finding: FindingRecord | None) -> None:
    st.subheader("M1: KPI Tree, Operational Diagnostics & Kitagawa Mix-Shift")
    if finding:
        st.info(f"**Verified Finding (`{finding.module}`):** {finding.business_takeaway}")

    kpi = details.get("kpi_tree", {})
    if not kpi:
        st.warning("M1 detail payload missing. Re-run the pipeline from the sidebar.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Delivered Orders", f"{kpi['total_orders']:,}")
    c2.metric("Overall 1-Star Rate", f"{kpi['overall_1_star_rate']*100:.1f}%")
    c3.metric("Late Delivery Rate", f"{kpi['late_delivery_rate']*100:.1f}%")
    c4.metric(
        "1-Star Rate (Late vs On-Time)",
        f"{kpi['one_star_rate_late']*100:.1f}%",
        f"{(kpi['one_star_rate_late']-kpi['one_star_rate_ontime'])*100:+.1f}pp",
        delta_color="inverse",
    )

    ops = details.get("operational_diagnostics", {})
    if ops:
        st.markdown("#### Seller vs. Carrier & Route Diagnostics (Track 1 11-Parameter Mart)")
        o1, o2, o3, o4, o5 = st.columns(5)
        o1.metric("Avg Seller Dispatch Delay", f"{ops.get('avg_seller_dispatch_delay_days', 0):+.1f} d")
        o2.metric("Avg Carrier Transit", f"{ops.get('avg_carrier_transit_days', 0):.1f} d")
        o3.metric("Avg Shipping Distance", f"{ops.get('avg_distance_km', 0):,.0f} km")
        o4.metric("Interstate Orders", f"{ops.get('interstate_share_pct', 0):.1f}%")
        o5.metric("Boleto Payment Share", f"{ops.get('boleto_share_pct', 0):.1f}%")

    presets = details.get("window_presets", {})
    ctrl_l, ctrl_r = st.columns([2, 1])
    active_win = details.get("comparison_windows", {})
    reg_records = details.get("region_decomposition", [])
    state_records = details.get("state_decomposition", [])
    cat_records = details.get("category_decomposition", [])

    if presets:
        preset_keys = list(presets.keys())
        with ctrl_l:
            chosen_key = st.selectbox(
                "Historical Comparison Window",
                preset_keys,
                format_func=lambda k: presets[k]["label"],
                key="m1_window_preset",
            )
        p = presets[chosen_key]
        active_win = p
        reg_records = p.get("region_decomposition", reg_records)
        state_records = p.get("state_decomposition", state_records)
        cat_records = p.get("category_decomposition", cat_records)

    with ctrl_r:
        geo_level = st.radio("Geography Granularity", ["Macro-Region", "State (Top 10)"], horizontal=True, key="m1_geo_lvl")

    st.markdown(
        f"**Window Comparison:** `{active_win.get('baseline')}` ({active_win.get('baseline_1_star_rate', 0)*100:.1f}%) "
        f"vs. `{active_win.get('shock')}` ({active_win.get('shock_1_star_rate', 0)*100:.1f}%) "
        f"→ **Total Shift: `{active_win.get('delta_total', 0)*100:+.2f}pp`** "
        f"(Within-Segment Rate: `{active_win.get('rate_effect_total', 0)*100:+.2f}pp` | "
        f"Volume Mix-Shift: `{active_win.get('mix_effect_total', 0)*100:+.2f}pp`)"
    )

    col_l, col_r = st.columns(2)
    cat_df = pd.DataFrame(cat_records)

    with col_l:
        if geo_level == "Macro-Region":
            geo_df = pd.DataFrame(reg_records)
            x_col = "macro_region"
            title_txt = "1-Star Shift Contribution by Macro-Region (pp)"
        else:
            geo_df = pd.DataFrame(state_records)
            if not geo_df.empty:
                geo_df = geo_df.assign(_abs=geo_df["total_contribution"].abs()).sort_values("_abs", ascending=False).head(10)
            x_col = "customer_state"
            title_txt = "1-Star Shift Contribution — Top 10 States by Impact (pp)"

        if not geo_df.empty:
            fig = go.Figure()
            fig.add_bar(name="Rate Effect (pp)", x=geo_df[x_col], y=geo_df["rate_effect"] * 100, marker_color="#1a73e8")
            fig.add_bar(name="Mix-Shift Effect (pp)", x=geo_df[x_col], y=geo_df["mix_effect"] * 100, marker_color="#fbbc04")
            fig.update_layout(title=title_txt, barmode="relative", height=360, yaxis_title="Contribution (pp)")
            st.plotly_chart(fig, width="stretch")

    with col_r:
        if not cat_df.empty:
            fig2 = go.Figure()
            fig2.add_bar(name="Rate Effect (pp)", x=cat_df["category_group"], y=cat_df["rate_effect"] * 100, marker_color="#34a853")
            fig2.add_bar(name="Mix-Shift Effect (pp)", x=cat_df["category_group"], y=cat_df["mix_effect"] * 100, marker_color="#ea4335")
            fig2.update_layout(title="1-Star Shift Contribution by Category (pp)", barmode="relative", height=360, yaxis_title="Contribution (pp)")
            st.plotly_chart(fig2, width="stretch")

    with st.expander("View Exact Region & State Decomposition Tables"):
        st.markdown("**By Macro-Region**")
        st.dataframe(pd.DataFrame(reg_records), width="stretch")
        if state_records:
            st.markdown("**By State (All 27 Brazilian States)**")
            st.dataframe(pd.DataFrame(state_records), width="stretch")
