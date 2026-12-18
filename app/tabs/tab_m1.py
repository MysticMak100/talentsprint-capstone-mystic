"""Tab 1: M1 KPI Tree, Operational Diagnostics & Exact Segment Mix-Shift Decomposition (Track 1)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common.schema import FindingRecord


def render(details: dict, finding: FindingRecord | None) -> None:
    st.subheader("M1: KPI Tree, Operational Diagnostics & Kitagawa Mix-Shift")
    st.caption(
        "In plain English: Pinpoints whether 1-star review spikes came from delivery companies, sellers, "
        "specific regions/categories getting worse, or simply selling more in harder categories."
    )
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

    # New operational breakdown row: Carrier vs Seller vs Both, Delay Buckets, Same-State vs Cross-State
    split_rows = details.get("late_root_cause_split", [])
    bucket_rows = details.get("delay_buckets", [])
    route_rows = details.get("route_type_split", [])
    if split_rows or bucket_rows or route_rows:
        d_c1, d_c2, d_c3 = st.columns(3)
        with d_c1:
            if split_rows:
                sp_df = pd.DataFrame(split_rows).iloc[::-1]
                fig_sp = go.Figure()
                fig_sp.add_bar(
                    y=sp_df["cause"],
                    x=sp_df["share_of_late_pct"],
                    orientation="h",
                    marker_color=["#5f6368", "#fbbc04", "#1a73e8"][: len(sp_df)],
                    text=[f"{p:.1f}%" for p in sp_df["share_of_late_pct"]],
                    textposition="outside",
                )
                fig_sp.update_layout(
                    title="MECE Late-Order Split: Carrier vs. Seller",
                    xaxis_title="Share of Late Orders (%)",
                    xaxis=dict(range=[0, max(float(sp_df["share_of_late_pct"].max()) * 1.25, 20)]),
                    height=300,
                    margin=dict(l=10, r=20, t=40, b=35),
                )
                st.plotly_chart(fig_sp, width="stretch")
        with d_c2:
            if bucket_rows:
                b_df = pd.DataFrame(bucket_rows)
                fig_bk = go.Figure()
                fig_bk.add_bar(
                    x=b_df["bucket"],
                    y=b_df["one_star_rate_pct"],
                    marker_color="#ea4335",
                    text=[f"{v:.0f}%" for v in b_df["one_star_rate_pct"]],
                    textposition="outside",
                )
                fig_bk.update_layout(
                    title="1-Star Rate by Delay Bucket",
                    yaxis_title="1-Star Rate (%)",
                    yaxis=dict(range=[0, min(max(float(b_df["one_star_rate_pct"].max()) * 1.2, 20), 108)]),
                    height=300,
                    margin=dict(l=10, r=15, t=40, b=35),
                )
                st.plotly_chart(fig_bk, width="stretch")
        with d_c3:
            if route_rows:
                r_df = pd.DataFrame(route_rows)
                fig_rt = go.Figure()
                for status, color in [("On Time", "#1a73e8"), ("Late", "#ea4335")]:
                    sub = r_df[r_df["delivery_status"] == status]
                    if not sub.empty:
                        fig_rt.add_bar(
                            name=status,
                            x=sub["route_type"],
                            y=sub["one_star_rate_pct"],
                            marker_color=color,
                            text=[f"{v:.1f}%" for v in sub["one_star_rate_pct"]],
                            textposition="outside",
                        )
                fig_rt.update_layout(
                    title="Same-State vs. Cross-State 1-Star Rate",
                    barmode="group",
                    yaxis_title="1-Star Rate (%)",
                    yaxis=dict(range=[0, min(max(float(r_df["one_star_rate_pct"].max()) * 1.25, 20), 108)]),
                    height=300,
                    margin=dict(l=10, r=15, t=40, b=35),
                )
                st.plotly_chart(fig_rt, width="stretch")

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
