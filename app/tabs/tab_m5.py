"""Tab 5: M5 EconML CausalForestDML, Overlap Checks & Live Interactive ROI Simulator (Track 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common.schema import FindingRecord


def _live_policy_row(
    df: pd.DataFrame,
    mask: np.ndarray,
    name: str,
    cost_brl: float,
    eff: float,
    ltv_mult: float,
) -> dict:
    n_tgt = int(mask.sum())
    if n_tgt == 0:
        return {
            "policy": name,
            "orders_targeted": 0,
            "pct_orders_targeted": 0.0,
            "intervention_cost_brl": 0.0,
            "expected_1_stars_prevented": 0.0,
            "expected_ltv_saved_brl": 0.0,
            "net_profit_brl": 0.0,
            "roi_pct": 0.0,
        }
    sub = df.loc[mask]
    prevented = sub["p_late_hat"] * eff * np.maximum(sub["cate_hat"], 0.0)
    ltv_saved = float((prevented * sub["order_value_brl"] * ltv_mult).sum())
    cost = float(n_tgt * cost_brl)
    net = ltv_saved - cost
    return {
        "policy": name,
        "orders_targeted": n_tgt,
        "pct_orders_targeted": round(n_tgt / len(df) * 100.0, 1),
        "intervention_cost_brl": round(cost, 2),
        "expected_1_stars_prevented": round(float(prevented.sum()), 1),
        "expected_ltv_saved_brl": round(ltv_saved, 2),
        "net_profit_brl": round(net, 2),
        "roi_pct": round(net / max(cost, 1.0) * 100.0, 1),
    }


def render(details: dict, finding: FindingRecord | None) -> None:
    st.subheader("M5: Causal ML (EconML CausalForestDML) & Live Targeting ROI Simulator")
    st.caption(
        "In plain English: Finds which exact orders are worth paying extra to ship faster — and lets you slide "
        "shipping cost and repeat-customer value to test break-even profit live."
    )
    if finding:
        st.info(f"**Verified Finding (`{finding.module}`):** {finding.business_takeaway}")

    seg_df = pd.DataFrame(details.get("segment_by_tier_category", []))
    roi_df = pd.DataFrame(details.get("roi_comparison", []))
    overlap = details.get("overlap_and_balance", {})
    if seg_df.empty:
        st.warning("M5 detail payload missing.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Held-Out Forest ATE", f"{details.get('overall_cf_ate', 0)*100:+.1f}pp")
    c2.metric("High-Value vs. Standard CATE", f"{details.get('cate_ratio_high_vs_standard', 1.0):.2f}x")
    c3.metric(
        "IPW Max SMD",
        f"{overlap.get('max_smd_ipw', 0):.3f}",
        f"Before: {overlap.get('max_smd_before', 0):.3f}",
        delta_color="off",
    )
    c4.metric(
        "Overlap [0.05, 0.95]",
        f"{overlap.get('pct_in_005_095', 0):.1f}%",
        "PASS" if overlap.get("min_25_per_arm_passed") else "CHECK",
        delta_color="off",
    )

    # Live Interactive ROI Simulator Sliders (Track 5/6 upgrade)
    scored_rows = details.get("scored_holdout_sample", [])
    assump = details.get("assumptions", {})
    if scored_rows:
        st.markdown("#### Live Interactive ROI Simulator (Adjust Business Assumptions)")
        sl1, sl2, sl3, sl4 = st.columns(4)
        cost_brl = sl1.slider("Expedite Cost (R$/order)", 5.0, 50.0, float(assump.get("expedite_cost_brl", 18.0)), 1.0)
        eff_pct = sl2.slider("Late Prevention Efficiency (%)", 20, 95, int(round(assump.get("late_prevention_efficiency", 0.65) * 100)), 5)
        ltv_mult = sl3.slider("Retained LTV Multiplier (×)", 0.5, 3.0, float(assump.get("churn_ltv_multiplier", 1.4)), 0.1)
        topk_pct = sl4.slider("Top-K Coverage (%)", 5, 50, 25, 5)

        sdf = pd.DataFrame(scored_rows)
        eff = eff_pct / 100.0
        sdf["net_val"] = sdf["p_late_hat"] * eff * np.maximum(sdf["cate_hat"], 0.0) * sdf["order_value_brl"] * ltv_mult - cost_brl
        rng = np.random.default_rng(42)
        n = len(sdf)
        cut = float(np.quantile(sdf["net_val"], 1.0 - topk_pct / 100.0))
        live_rows = [
            _live_policy_row(sdf, np.ones(n, dtype=bool), "Blanket Expedite (100%)", cost_brl, eff, ltv_mult),
            _live_policy_row(sdf, rng.random(n) < (topk_pct / 100.0), f"Random {topk_pct}% Expedite", cost_brl, eff, ltv_mult),
            _live_policy_row(sdf, (sdf["is_weather_holiday_risk"] == 1).to_numpy(), "Weather / Holiday Risk", cost_brl, eff, ltv_mult),
            _live_policy_row(sdf, (sdf["net_val"] >= cut).to_numpy(), f"CausalForestDML Top {topk_pct}%", cost_brl, eff, ltv_mult),
            _live_policy_row(sdf, (sdf["net_val"] > 0.0).to_numpy(), "CausalForestDML Positive-ROI", cost_brl, eff, ltv_mult),
        ]
        roi_df = pd.DataFrame(live_rows)
        st.caption(
            f"Simulated live on **{n:,}** held-out orders (zero model refit). "
            f"Move any slider to test break-even economics."
        )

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
        fig_c.update_layout(title="Top 10 Segments by Estimated CATE (pp)", xaxis_title="Estimated CATE (pp)", height=380)
        st.plotly_chart(fig_c, width="stretch")

    with col_r:
        if not roi_df.empty:
            fig_r = go.Figure()
            fig_r.add_bar(
                x=roi_df["policy"],
                y=roi_df["net_profit_brl"],
                marker_color=["#ea4335" if v < 0 else "#34a853" for v in roi_df["net_profit_brl"]],
                text=[f"R${v:,.0f} ({r:+.0f}%)" for v, r in zip(roi_df["net_profit_brl"], roi_df["roi_pct"])],
                textposition="outside",
            )
            fig_r.update_layout(title="Targeting Policy Net Profit (BRL)", yaxis_title="Net Profit (BRL)", height=380)
            st.plotly_chart(fig_r, width="stretch")

    st.markdown("#### 5-Policy ROI Comparison Table (Out-of-Sample)")
    st.dataframe(roi_df, width="stretch")

    d1, d2 = st.columns(2)
    with d1:
        gain_df = pd.DataFrame(details.get("gain_curve", []))
        if not gain_df.empty:
            fig_g = go.Figure()
            fig_g.add_scatter(x=gain_df["pct_targeted"], y=gain_df["causal_share_saved_pct"], mode="lines+markers", name="CausalForestDML Ranking", line=dict(color="#34a853", width=2.5))
            fig_g.add_scatter(x=gain_df["pct_targeted"], y=gain_df["random_share_saved_pct"], mode="lines", name="Random Targeting", line=dict(color="#9aa0a6", dash="dash"))
            fig_g.update_layout(title="Out-of-Sample Cumulative Value Gain Curve", xaxis_title="% of Orders Targeted", yaxis_title="% of Total Expected Value Saved", height=320)
            st.plotly_chart(fig_g, width="stretch")

    with d2:
        if overlap.get("hist_centers"):
            fig_o = go.Figure()
            fig_o.add_bar(x=overlap["hist_centers"], y=overlap["hist_control_density"], name="On-Time (T=0)", marker_color="#1a73e8", opacity=0.55)
            fig_o.add_bar(x=overlap["hist_centers"], y=overlap["hist_treated_density"], name="Late (T=1)", marker_color="#ea4335", opacity=0.55)
            fig_o.update_layout(title="Propensity Score Overlap Distribution", barmode="overlay", xaxis_title="P(Late | W)", yaxis_title="Density", height=320)
            st.plotly_chart(fig_o, width="stretch")
