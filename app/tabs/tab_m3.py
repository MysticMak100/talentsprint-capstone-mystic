"""Tab 3: M3 Statistical Power, Benjamini-Hochberg FDR, Analytical Bayesian Lift & Synthetic MAE (Track 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from src.common.schema import FindingRecord


def render(details: dict, f_fdr: FindingRecord | None, f_bench: FindingRecord | None) -> None:
    st.subheader("M3: Statistical Guardrails & Known-Ground-Truth Benchmark")
    st.caption(
        "In plain English: Checks which region-category groups are large enough to trust, protects against false alarms "
        "when running dozens of tests at once, and proves our fair method beats raw averages on a known-answer test."
    )
    if f_fdr:
        st.info(f"**Guardrail Summary (`{f_fdr.module}`):** {f_fdr.business_takeaway}")
    if f_bench:
        st.success(f"**Synthetic Ground-Truth Proof (`{f_bench.module}`):** {f_bench.business_takeaway}")

    summ = details.get("summary", {})
    slices_df = pd.DataFrame(details.get("slices", []))
    bayes = details.get("overall_bayesian", {})
    bench = details.get("synthetic_benchmark", {})
    if slices_df.empty:
        st.warning("M3 detail payload missing.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Slices Tested", f"{summ.get('n_slices_tested', 0)}")
    c2.metric(
        "Pass BH-FDR (q < 0.05)",
        f"{summ.get('n_fdr_bh_q_lt_005', 0)}",
        f"BY: {summ.get('n_fdr_by_q_lt_005', 0)} · Bonf: {summ.get('n_bonferroni_sig', 0)}",
        delta_color="off",
    )
    c3.metric("Underpowered (<80%)", f"{summ.get('n_underpowered_slices', 0)}")
    c4.metric("Analytical P(Lift > 0)", f"{bayes.get('bayesian_prob_positive', 0)*100:.2f}%")

    col_l, col_r = st.columns(2)

    with col_l:
        x_grid = np.linspace(0.01, 0.70, 240)
        y_on = stats.beta.pdf(x_grid, bayes["alpha_ontime"], bayes["beta_ontime"])
        y_late = stats.beta.pdf(x_grid, bayes["alpha_late"], bayes["beta_late"])
        fig_b = go.Figure()
        fig_b.add_scatter(x=x_grid * 100, y=y_on, fill="tozeroy", name="On-Time 1-Star Posterior", line=dict(color="#1a73e8"))
        fig_b.add_scatter(x=x_grid * 100, y=y_late, fill="tozeroy", name="Late 1-Star Posterior", line=dict(color="#ea4335"))
        fig_b.update_layout(title="Exact Conjugate Beta-Binomial Posteriors (scipy/numpy, no PyMC)", xaxis_title="1-Star Review Rate (%)", yaxis_title="Posterior Density", height=350)
        st.plotly_chart(fig_b, width="stretch")

    with col_r:
        if bench:
            fig_m = go.Figure()
            labels = ["Naive Correlation", "IPW Causal", "Doubly-Robust AIPW"]
            ests = [bench["naive_estimate"] * 100, bench["ipw_estimate"] * 100, bench["aipw_causal_estimate"] * 100]
            maes = [bench["naive_mae"] * 100, bench["ipw_mae"] * 100, bench["aipw_causal_mae"] * 100]
            fig_m.add_bar(
                x=labels,
                y=ests,
                text=[f"{e:+.1f}pp (MAE {m:.2f})" for e, m in zip(ests, maes)],
                textposition="outside",
                marker_color=["#ea4335", "#fbbc04", "#34a853"],
            )
            fig_m.add_hline(y=bench["true_ate"] * 100, line_dash="dash", line_color="#202124", annotation_text=f"True tau* = +{bench['true_ate']*100:.1f}pp")
            fig_m.update_layout(title="Synthetic Ground-Truth Benchmark: Naive vs. Causal ATE & MAE", yaxis_title="Estimated Lift (pp)", height=350)
            st.plotly_chart(fig_m, width="stretch")

    mde_sens = pd.DataFrame(details.get("mde_sensitivity", []))
    if not mde_sens.empty:
        fig_s = go.Figure()
        fig_s.add_bar(name="Well-Powered (≥80%)", x=mde_sens["mde_pp"], y=mde_sens["powered_slices"], marker_color="#34a853")
        fig_s.add_bar(name="Underpowered (<80%)", x=mde_sens["mde_pp"], y=mde_sens["underpowered_slices"], marker_color="#fbbc04")
        fig_s.update_layout(
            title="Multi-MDE Power Sensitivity: How Many Slices Reach 80% Power?",
            barmode="stack",
            yaxis_title="Number of Slices",
            xaxis_title="Minimum Detectable Effect (MDE)",
            height=260,
        )
        st.plotly_chart(fig_s, width="stretch")

    st.markdown("#### Region × Category Slice Screening (Power + BH-FDR + BY + Bonferroni + Bayesian Lift)")
    only_powered = st.checkbox("Show only well-powered slices (≥80% power at +5pp MDE)", value=False, key="m3_only_powered")
    view_df = slices_df[~slices_df["is_underpowered"]] if only_powered else slices_df
    show_cols = [
        "slice", "n_total", "n_late", "observed_lift", "p_value", "fdr_bh_q",
        "passes_fdr_bh", "passes_fdr_by", "passes_bonferroni", "power_mde_5pp",
        "is_underpowered", "bayesian_prob_positive",
    ]
    st.dataframe(view_df[show_cols], width="stretch", height=340)
