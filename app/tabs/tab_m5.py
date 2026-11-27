"""Tab 5: M5 EconML CausalForestDML Segment CATE & Targeting ROI Comparison (Track 5)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common.schema import FindingRecord


def render(details: dict, finding: FindingRecord | None) -> None:
    st.subheader("M5: Causal ML (EconML CausalForestDML) & Targeting ROI Simulator")
    if finding:
        st.info(f"**Verified Finding (`{finding.module}`):** {finding.business_takeaway}")

    seg_df = pd.DataFrame(details.get("segment_by_tier_category", []))
    roi_df = pd.DataFrame(details.get("roi_comparison", []))
    if seg_df.empty:
        st.warning("M5 detail payload missing.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Held-Out Forest ATE", f"{details.get('overall_cf_ate', 0)*100:+.1f}pp")
    c2.metric("High-Value vs. Standard CATE Ratio", f"{details.get('cate_ratio_high_vs_standard', 1.0):.2f}x")
    best_roi = roi_df["roi_pct"].max() if not roi_df.empty else 0.0
    c3.metric("Best Targeted Policy Net ROI", f"{best_roi:+.1f}%")

    col_l, col_r = st.columns(2)
    with col_l:
        seg_df["label"] = seg_df["value_tier"] + " | " + seg_df["category_group"]
        top_seg = seg_df.head(10).iloc[::-1]
        fig_c = go.Figure()
        fig_c.add_bar(
            y=top_seg["label"],
            x=top_seg["mean_cate"] * 100,
            orientation="h",
            marker_color="#1a73e8",
            text=[f"{v*100:+.1f}pp" for v in top_seg["mean_cate"]],
            textposition="outside",
        )
        fig_c.update_layout(title="Top 10 Segments by Estimated CATE (1-Star Penalty from Late Delivery)", xaxis_title="Estimated CATE (pp)", height=380)
        st.plotly_chart(fig_c, width="stretch")

    with col_r:
        if not roi_df.empty:
            fig_r = go.Figure()
            fig_r.add_bar(
                x=roi_df["policy"],
                y=roi_df["net_profit_brl"],
                marker_color=["#ea4335" if v < 0 else "#34a853" for v in roi_df["net_profit_brl"]],
                text=[f"R${v:,.0f} ({r:+.0f}% ROI)" for v, r in zip(roi_df["net_profit_brl"], roi_df["roi_pct"])],
                textposition="outside",
            )
            fig_r.update_layout(title="Out-of-Sample Targeting Policy Net Profit (BRL)", yaxis_title="Net Profit (BRL)", height=380)
            st.plotly_chart(fig_r, width="stretch")

    st.markdown("#### Targeting ROI Policy Comparison Table (Held-Out Test Split)")
    st.dataframe(roi_df, width="stretch")
