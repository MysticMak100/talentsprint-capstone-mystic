"""Tab 1: M1 KPI Tree & Exact Segment Mix-Shift Decomposition (Track 1)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common.schema import FindingRecord


def render(details: dict, finding: FindingRecord | None) -> None:
    st.subheader("M1: KPI Tree & Kitagawa Mix-Shift Contribution")
    if finding:
        st.info(f"**Verified Finding (`{finding.module}`):** {finding.business_takeaway}")

    kpi = details.get("kpi_tree", {})
    if not kpi:
        st.warning("M1 detail payload missing. Re-run `python run_poc.py`.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Delivered Orders", f"{kpi['total_orders']:,}")
    c2.metric("Overall 1-Star Rate", f"{kpi['overall_1_star_rate']*100:.1f}%")
    c3.metric("Late Delivery Rate", f"{kpi['late_delivery_rate']*100:.1f}%")
    c4.metric("1-Star Rate (Late vs On-Time)", f"{kpi['one_star_rate_late']*100:.1f}%", f"{(kpi['one_star_rate_late']-kpi['one_star_rate_ontime'])*100:+.1f}pp")

    win = details.get("comparison_windows", {})
    st.markdown(
        f"**Window Comparison:** `{win.get('baseline')}` ({win.get('baseline_1_star_rate', 0)*100:.1f}%) "
        f"vs. `{win.get('shock')}` ({win.get('shock_1_star_rate', 0)*100:.1f}%) "
        f"-> **Total Shift: `{win.get('delta_total', 0)*100:+.2f}pp`** "
        f"(Within-Segment Rate: `{win.get('rate_effect_total', 0)*100:+.2f}pp` | Volume Mix-Shift: `{win.get('mix_effect_total', 0)*100:+.2f}pp`)"
    )

    col_l, col_r = st.columns(2)
    reg_df = pd.DataFrame(details.get("region_decomposition", []))
    cat_df = pd.DataFrame(details.get("category_decomposition", []))

    with col_l:
        if not reg_df.empty:
            fig = go.Figure()
            fig.add_bar(name="Rate Effect (pp)", x=reg_df["macro_region"], y=reg_df["rate_effect"] * 100, marker_color="#1a73e8")
            fig.add_bar(name="Mix-Shift Effect (pp)", x=reg_df["macro_region"], y=reg_df["mix_effect"] * 100, marker_color="#fbbc04")
            fig.update_layout(title="1-Star Shift Contribution by Macro-Region (pp)", barmode="relative", height=360, yaxis_title="Contribution (pp)")
            st.plotly_chart(fig, width="stretch")

    with col_r:
        if not cat_df.empty:
            fig2 = go.Figure()
            fig2.add_bar(name="Rate Effect (pp)", x=cat_df["category_group"], y=cat_df["rate_effect"] * 100, marker_color="#34a853")
            fig2.add_bar(name="Mix-Shift Effect (pp)", x=cat_df["category_group"], y=cat_df["mix_effect"] * 100, marker_color="#ea4335")
            fig2.update_layout(title="1-Star Shift Contribution by Category (pp)", barmode="relative", height=360, yaxis_title="Contribution (pp)")
            st.plotly_chart(fig2, width="stretch")

    with st.expander("View Exact Region Decomposition Table"):
        st.dataframe(reg_df, width="stretch")
