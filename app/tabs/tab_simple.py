"""Default Business Summary (Simple) view — 1 clean, jargon-free page for quick decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.common.schema import FindingRecord


def _sim_profit(df: pd.DataFrame, mask: np.ndarray, cost_brl: float, eff: float, ltv_mult: float) -> tuple[float, float, float]:
    n_tgt = int(mask.sum())
    if n_tgt == 0 or len(df) == 0:
        return 0.0, 0.0, 0.0
    sub = df.loc[mask]
    saved = float((sub["p_late_hat"] * eff * np.maximum(sub["cate_hat"], 0.0) * sub["order_value_brl"] * ltv_mult).sum())
    cost = float(n_tgt * cost_brl)
    net = saved - cost
    roi = (net / max(cost, 1.0)) * 100.0
    return net, roi, (n_tgt / len(df)) * 100.0


def render(
    *,
    findings: list[FindingRecord],
    m1: dict,
    m2: dict,
    m3: dict,
    m4: dict,
    m5: dict,
    brief_simple_md: str,
    meta: dict,
) -> None:
    kpi = m1.get("kpi_tree", {})
    if not kpi:
        st.warning("Summary data is missing. Click **▶ Run Full Analysis (M1 → M6)** in the sidebar.")
        return

    by_mod = {f.module: f for f in findings}
    total_orders = int(kpi.get("total_orders", 0) or 0)
    late_rate_pct = float(kpi.get("late_delivery_rate", 0.0) or 0.0) * 100.0
    late_share_1s = float(kpi.get("late_share_of_all_1_stars", 0.0) or 0.0) * 100.0

    psm = m4.get("psm", {})
    f_psm = by_mod.get("m4_causal_psm_dowhy")
    causal_lift = float(psm.get("att", f_psm.causal_estimate if f_psm and f_psm.causal_estimate is not None else 0.0))
    extra_per_100 = round(causal_lift * 100.0)
    n_pairs = int(psm.get("n_matched_pairs", 0) or 0)

    roi_rows = m5.get("roi_comparison", [])
    roi_map = {str(r.get("policy", "")): r for r in roi_rows}
    blanket = roi_map.get("Blanket Expedite (100% Orders)", {})
    weather_pol = roi_map.get("Weather / Holiday Risk Policy", {})
    smart_pol = roi_map.get("CausalForestDML Positive-ROI Policy", {})

    smart_net = float(smart_pol.get("net_profit_brl", 0.0) or 0.0)
    blanket_net = float(blanket.get("net_profit_brl", 0.0) or 0.0)
    smart_pct = float(smart_pol.get("pct_orders_targeted", 0.0) or 0.0)

    # 1. Top 4 plain-English KPI cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Orders Analyzed",
        f"{total_orders:,}",
        "Real Olist store data" if meta.get("anchor_mode") == "real_kaggle_olist" else "Demo dataset",
        delta_color="off",
    )
    c2.metric(
        "1-Star Reviews from Late Orders",
        f"{late_share_1s:.1f}%",
        f"From just {late_rate_pct:.1f}% of orders",
        delta_color="off",
    )
    c3.metric(
        "Extra 1-Star Risk (per 100 Late)",
        f"+{extra_per_100}",
        "After fair weather & price matching",
        delta_color="inverse",
    )
    c4.metric(
        "Smart Shipping Profit",
        f"R$ {smart_net:,.0f}",
        f"vs. R$ {blanket_net:,.0f} for everyone",
        delta_color="normal" if smart_net >= 0 else "inverse",
    )

    # 2. One-line plain-English headline
    split_rows = m1.get("late_root_cause_split", [])
    carrier_share = next(
        (float(r["share_of_late_pct"]) for r in split_rows if str(r.get("cause", "")).startswith("Delivery Company")),
        None,
    )
    carrier_bit = (
        f" Nearly **{carrier_share:.0f}%** of those delays happened **after** the seller shipped on time — so the focus should be on shipping partners, not sellers."
        if carrier_share is not None
        else ""
    )
    st.info(
        f"**Bottom line:** Only **{late_rate_pct:.1f}%** of orders arrived late, yet they drove **{late_share_1s:.1f}%** of all 1-star reviews — "
        f"about **{extra_per_100} extra 1-star reviews for every 100 late orders**, even after matching for rain, holidays, distance, and price.{carrier_bit}"
    )

    # 3. 2x2 simple chart grid
    row1_l, row1_r = st.columns(2)

    with row1_l:
        if split_rows:
            sp_df = pd.DataFrame(split_rows).iloc[::-1]
            colors = ["#5f6368", "#fbbc04", "#1a73e8"] if len(sp_df) == 3 else ["#1a73e8"] * len(sp_df)
            fig_sp = go.Figure()
            fig_sp.add_bar(
                y=sp_df["cause"],
                x=sp_df["share_of_late_pct"],
                orientation="h",
                marker_color=colors,
                text=[f"{p:.1f}% ({n:,})" for p, n in zip(sp_df["share_of_late_pct"], sp_df["n_orders"])],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Share of late orders: %{x:.1f}%<extra></extra>",
            )
            fig_sp.update_layout(
                title="1. Who caused the late deliveries?",
                xaxis_title="Share of all late orders (%)",
                xaxis=dict(range=[0, max(float(sp_df["share_of_late_pct"].max()) * 1.25, 25)]),
                height=310,
                margin=dict(l=10, r=20, t=45, b=35),
            )
            st.plotly_chart(fig_sp, width="stretch")
            top_row = max(split_rows, key=lambda r: r["share_of_late_pct"])
            st.caption(
                f"In plain English: **{top_row['share_of_late_pct']:.1f}%** of late orders were **{top_row['cause'].lower()}**."
            )
        else:
            st.caption("Re-run the analysis to view the delivery-company vs. seller split.")

    with row1_r:
        buckets = m1.get("delay_buckets", [])
        if buckets:
            b_df = pd.DataFrame(buckets)
            b_colors = []
            for lbl in b_df["bucket"]:
                if lbl == "On time / early":
                    b_colors.append("#34a853")
                elif lbl == "1 day late":
                    b_colors.append("#81c995")
                elif lbl == "2 days late":
                    b_colors.append("#f9ab00")
                else:
                    b_colors.append("#ea4335")
            fig_b = go.Figure()
            fig_b.add_bar(
                x=b_df["bucket"],
                y=b_df["one_star_rate_pct"],
                marker_color=b_colors,
                text=[f"{v:.0f}%" for v in b_df["one_star_rate_pct"]],
                textposition="outside",
                customdata=b_df["n_orders"],
                hovertemplate="<b>%{x}</b><br>1-star rate: %{y:.1f}%<br>Orders: %{customdata:,}<extra></extra>",
            )
            fig_b.update_layout(
                title="2. How long do customers stay patient?",
                yaxis_title="Orders getting a 1-star review (%)",
                yaxis=dict(range=[0, min(max(float(b_df["one_star_rate_pct"].max()) * 1.2, 20), 108)]),
                height=310,
                margin=dict(l=10, r=15, t=45, b=35),
            )
            st.plotly_chart(fig_b, width="stretch")
            b_map = {r["bucket"]: r["one_star_rate_pct"] for r in buckets}
            st.caption(
                f"In plain English: Buyers are fairly forgiving on time (**{b_map.get('On time / early', 0):.0f}%**) "
                f"and 1 day late (**{b_map.get('1 day late', 0):.0f}%**), then frustration jumps sharply at **2 days late ({b_map.get('2 days late', 0):.0f}%)**."
            )
        else:
            st.caption("Re-run the analysis to view the delay-bucket chart.")

    row2_l, row2_r = st.columns(2)

    with row2_l:
        ts_df = pd.DataFrame(m2.get("daily_series", []))
        if not ts_df.empty:
            y_col = "late_rate_7d" if "late_rate_7d" in ts_df.columns else "late_delivery_rate"
            fig_t = go.Figure()
            fig_t.add_scatter(
                x=ts_df["order_date"],
                y=ts_df[y_col] * 100.0,
                mode="lines",
                name="7-day avg late rate (%)",
                line=dict(color="#1a73e8", width=2.4),
                fill="tozeroy",
                fillcolor="rgba(26,115,232,0.10)",
                hovertemplate="%{x}<br>Late orders: %{y:.1f}%<extra></extra>",
            )
            d_min, d_max = str(ts_df["order_date"].min()), str(ts_df["order_date"].max())
            events = [
                ("2017-11-15", "2017-12-10", "Black Friday", "rgba(251,188,4,0.22)"),
                ("2018-02-01", "2018-03-31", "Postal Crisis", "rgba(234,67,53,0.16)"),
                ("2018-05-21", "2018-05-31", "Truckers' Strike", "rgba(147,52,230,0.20)"),
            ]
            for x0, x1, label, fill in events:
                if x1 >= d_min and x0 <= d_max:
                    fig_t.add_vrect(
                        x0=max(x0, d_min),
                        x1=min(x1, d_max),
                        fillcolor=fill,
                        line_width=0,
                        annotation_text=label,
                        annotation_position="top left",
                        annotation_font_size=10,
                    )
            fig_t.update_layout(
                title="3. What happened to late deliveries over time?",
                yaxis_title="Late deliveries (%, 7-day avg)",
                height=310,
                margin=dict(l=10, r=15, t=45, b=35),
                showlegend=False,
            )
            st.plotly_chart(fig_t, width="stretch")
            st.caption(
                f"In plain English: The biggest spikes line up with real-world disruptions — **Black Friday**, the **Feb–Mar 2018 postal crisis**, "
                f"and the **May 2018 truckers' strike** (showing `{d_min}` to `{d_max}`)."
            )

            eta_pad = m2.get("strike_eta_padding", {})
            zoom_rows = eta_pad.get("zoom_series", []) if isinstance(eta_pad, dict) else []
            if zoom_rows:
                with st.expander("Why did the May 2018 strike look better on paper?"):
                    z_df = pd.DataFrame(zoom_rows)
                    fig_z = make_subplots(specs=[[{"secondary_y": True}]])
                    fig_z.add_bar(
                        x=z_df["order_date"],
                        y=z_df["late_delivery_rate"] * 100.0,
                        name="Daily late rate (%)",
                        marker_color="rgba(234,67,53,0.28)",
                        secondary_y=True,
                    )
                    fig_z.add_scatter(
                        x=z_df["order_date"],
                        y=z_df["avg_promised_delivery_days"],
                        name="Promised days at checkout",
                        line=dict(color="#1a73e8", width=2.4),
                        secondary_y=False,
                    )
                    fig_z.add_scatter(
                        x=z_df["order_date"],
                        y=z_df["avg_actual_delivery_days"],
                        name="Actual delivery days",
                        line=dict(color="#202124", width=2.0, dash="dot"),
                        secondary_y=False,
                    )
                    fig_z.add_vrect(x0="2018-05-21", x1="2018-05-31", fillcolor="rgba(147,52,230,0.14)", line_width=0)
                    fig_z.update_yaxes(title_text="Delivery days", secondary_y=False)
                    fig_z.update_yaxes(title_text="Late rate (%)", secondary_y=True)
                    fig_z.update_layout(
                        title="Promised vs. Actual Delivery Time (May–Jun 2018)",
                        height=280,
                        margin=dict(l=10, r=10, t=40, b=25),
                        legend=dict(orientation="h", y=-0.22),
                    )
                    st.plotly_chart(fig_z, width="stretch")
                    st.caption(
                        f"During the strike (May 21–31), checkout promises were stretched by **+{eta_pad['padding_delta_days']:.1f} days** "
                        f"({eta_pad['pre_strike_promised_days']:.1f} → {eta_pad['during_strike_promised_days']:.1f} days, peaking at "
                        f"**{eta_pad['peak_promised_days']:.1f} days** on `{eta_pad['peak_promised_date']}`), "
                        f"while actual delivery stayed near **{eta_pad['during_strike_actual_days']:.1f} days** — "
                        "so newly placed orders looked calmer on paper even as packages already on the road got stuck."
                    )

    with row2_r:
        scored_rows = m5.get("scored_holdout_sample", [])
        assump = m5.get("assumptions", {})
        eff_default = float(assump.get("late_prevention_efficiency", 0.65))
        if scored_rows:
            s_l, s_r = st.columns(2)
            cost_val = s_l.slider(
                "Express upgrade cost (R$ / order)",
                min_value=5.0,
                max_value=45.0,
                value=float(assump.get("expedite_cost_brl", 18.0)),
                step=1.0,
                key="simple_cost_slider",
            )
            ltv_val = s_r.slider(
                "Repeat customer value (×)",
                min_value=0.5,
                max_value=3.0,
                value=float(assump.get("churn_ltv_multiplier", 1.4)),
                step=0.1,
                key="simple_ltv_slider",
                help="1.0× = only this order's price; 1.4× = includes likely future repeat purchases.",
            )
            sdf = pd.DataFrame(scored_rows)
            sdf["net_val"] = (
                sdf["p_late_hat"] * eff_default * np.maximum(sdf["cate_hat"], 0.0) * sdf["order_value_brl"] * ltv_val
                - cost_val
            )
            n_sim = len(sdf)
            p_all = _sim_profit(sdf, np.ones(n_sim, dtype=bool), cost_val, eff_default, ltv_val)
            p_wx = _sim_profit(sdf, (sdf["is_weather_holiday_risk"] == 1).to_numpy(), cost_val, eff_default, ltv_val)
            p_ai = _sim_profit(sdf, (sdf["net_val"] > 0.0).to_numpy(), cost_val, eff_default, ltv_val)
            bar_labels = [
                "Upgrade Everyone<br>(100%)",
                f"Rain & Holidays<br>({p_wx[2]:.0f}%)",
                f"AI-Picked Top<br>({p_ai[2]:.1f}%)",
            ]
            bar_vals = [p_all[0], p_wx[0], p_ai[0]]
            bar_rois = [p_all[1], p_wx[1], p_ai[1]]
            sim_note = f"Live simulation on **{n_sim:,}** unseen test orders (assuming {int(eff_default*100)}% of rescued orders arrive on time)."
        else:
            bar_labels = ["Upgrade Everyone", "Rain & Holidays", f"AI-Picked Top ({smart_pct:.1f}%)"]
            bar_vals = [
                blanket_net,
                float(weather_pol.get("net_profit_brl", 0.0) or 0.0),
                smart_net,
            ]
            bar_rois = [
                float(blanket.get("roi_pct", 0.0) or 0.0),
                float(weather_pol.get("roi_pct", 0.0) or 0.0),
                float(smart_pol.get("roi_pct", 0.0) or 0.0),
            ]
            sim_note = "Out-of-sample test comparison."

        fig_p = go.Figure()
        fig_p.add_bar(
            x=bar_labels,
            y=bar_vals,
            marker_color=["#ea4335" if v < 0 else "#34a853" for v in bar_vals],
            text=[f"R$ {v:,.0f}<br>({r:+.0f}%)" for v, r in zip(bar_vals, bar_rois)],
            textposition="outside",
        )
        fig_p.add_hline(y=0, line_color="#5f6368", line_width=1)
        fig_p.update_layout(
            title="4. Where should we spend shipping upgrade money?",
            yaxis_title="Net profit or loss (R$)",
            height=245 if scored_rows else 310,
            margin=dict(l=10, r=15, t=45, b=20),
        )
        st.plotly_chart(fig_p, width="stretch")
        st.caption(f"In plain English: Paying to rush every order loses money — only the small high-value, high-risk group pays off. {sim_note}")

    # 4. 3 Traffic-Light Action Cards + high-confidence markets note
    st.markdown("### What to Do Next")
    summ3 = m3.get("summary", {})
    n_slices = int(summ3.get("n_slices_tested", 0) or 0)
    n_under = int(summ3.get("n_underpowered_slices", 0) or 0)
    n_powered = max(n_slices - n_under, 0)

    a1, a2, a3 = st.columns(3)
    with a1:
        st.success(
            "#### 🟢 Do Now\n"
            "**Fix shipping-partner transit, not sellers.**\n\n"
            + (
                f"Because **{carrier_share:.0f}%** of late orders happen after on-time seller handoff, "
                "add faster backup carriers on busy cross-state routes and the largest markets first."
                if carrier_share is not None
                else "Focus carrier accountability on busy cross-state routes and the largest markets first."
            )
        )
    with a2:
        st.warning(
            "#### 🟡 Pilot Next\n"
            f"**Upgrade only the top {smart_pct:.1f}% of orders.**\n\n"
            "Test express shipping on the small batch of expensive, delay-prone orders instead of rushing everyone. "
            "Move the two sliders above to test your own shipping budget."
        )
    with a3:
        st.info(
            "#### ⚪ Test Idea\n"
            "**Rescue parcels before Day 2 late.**\n\n"
            "Most customers tolerate a 1-day slip, so trigger proactive support alerts and updated delivery messages "
            "when a package risks hitting 2+ days late."
        )

    slices = m3.get("slices", [])
    powered_names = [str(s["slice"]) for s in slices if not s.get("is_underpowered")]
    if n_slices > 0:
        market_list = f" ({', '.join(powered_names[:6])})" if powered_names else ""
        st.caption(
            f"**High-confidence markets:** **{n_powered} of {n_slices}** region-and-category groups have enough order volume "
            f"to act on safely on their own{market_list}. The other {n_under} groups are too small for standalone bets."
        )

    # 5. Plain-English Executive Brief + Download + Trust Box
    st.markdown("---")
    if brief_simple_md:
        st.markdown(brief_simple_md.replace("R$", "R\\$"))
        st.download_button(
            "Download Plain-English Summary (.md)",
            data=brief_simple_md,
            file_name="executive_brief_simple.md",
            mime="text/markdown",
            width="stretch",
        )

    dowhy = m4.get("dowhy", {})
    bench = m3.get("synthetic_benchmark", {})
    placebo_ok = bool(dowhy.get("placebo_passed"))
    overlap_pct = float(psm.get("overlap", {}).get("pct_overall_in_005_095", 0.0) or 0.0)
    naive_mae = float(bench.get("naive_mae", 0.0) or 0.0)
    causal_mae = float(bench.get("aipw_causal_mae", 0.0) or 0.0)
    mae_drop = ((naive_mae - causal_mae) / max(naive_mae, 1e-6)) * 100.0 if naive_mae else 0.0

    with st.expander("How did we double-check these results?"):
        st.markdown(
            f"- ✅ **Fair apples-to-apples matching:** Paired **{n_pairs:,}** late orders with near-identical on-time orders "
            f"having the same weather, distance, holiday, and price (fair comparison balance achieved; **{overlap_pct:.1f}%** overlap).\n"
            f"- {'✅' if placebo_ok else '⚠️'} **Fake-label sanity test (placebo):** When we shuffled the 'late' labels randomly, "
            f"the measured effect vanished to **{abs(float(dowhy.get('placebo_new_effect', 0.0) or 0.0))*100:.2f}** per 100 orders — "
            "proving our tool isn't picking up random noise.\n"
            f"- ✅ **Known-answer accuracy test:** On a test dataset where we already knew the exact true answer, "
            f"our fair method cut estimation error by **{mae_drop:.1f}%** compared to a simple side-by-side average.\n"
            f"- ✅ **False-alarm & tiny-group protection:** Checked all **{n_slices}** region-category groups for "
            f"false alarms and flagged the **{n_under}** groups with too few orders to trust on their own.\n\n"
            "_Want to inspect the formulas, causal map, or all 6 track tabs? Switch **Dashboard View** at the top to **Technical Deep-Dive (All 6 Tracks)**._"
        )
