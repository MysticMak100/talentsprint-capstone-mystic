"""M3: Statistical Guardrails — Power, BH-FDR, Analytical Bayesian Lift & Synthetic MAE Benchmark.

Owner: Track 3 (Statistical Guardrails, Bayesian Inference & Synthetic Benchmarks)

Protects CausalPulse against p-hacking, tiny underpowered slices, and unvalidated causal estimators:
  1. Fixed-MDE Statistical Power check (`NormalIndPower`, fixed MDE = +5pp, alpha = 0.05) across
     25+ disjoint Region x Category slices — never using circular post-hoc observed power.
  2. Multiple Hypothesis Testing control via Benjamini-Hochberg FDR (`q < 0.05`) alongside
     Benjamini-Yekutieli (BY) and Bonferroni comparisons to quantify false alarms blocked.
  3. Fast closed-form Analytical Bayesian Beta-Binomial lift (`scipy`/`numpy`, NO PyMC):
     exact Beta(1 + k, 1 + n - k) posteriors yielding `P(lift > 0)` and 95% credible intervals.
  4. Known-ground-truth Synthetic Benchmark comparing Naive diff-in-means MAE vs.
     Context-Adjusted Causal IPW/Regression MAE against the exact hidden truth `tau*`.

TODO(full-solution — Track 3):
  - Expand the synthetic ground-truth benchmark to score Track 4's PSM/DiD and Track 5's
    LinearDML/CausalForestDML on both ATE MAE and segment-level CATE MAE.
  - Add Normal-Normal conjugate Bayesian lift for continuous KPIs (`review_score`, `order_value_brl`).
  - Document the slice grid, FDR rationale (BH vs. BY vs. Bonferroni), and benchmark leaderboard
    in `memos/m3_statistical_guardrails.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

from src.common.config import DEFAULT_DB_PATH, DETAILS_DIR, GROUND_TRUTH_PATH
from src.common.schema import FindingRecord, RefutationChecks, StatisticalGuardrail


def compute_slice_power(
    p0: float,
    n_late: int,
    n_ontime: int,
    mde: float = 0.05,
    alpha: float = 0.05,
) -> Tuple[float, int]:
    """Compute fixed-MDE achieved power (never observed post-hoc power) and required n."""
    if n_late < 5 or n_ontime < 5:
        return 0.0, 9999
    p0_clip = float(np.clip(p0, 0.01, 0.90))
    p1_clip = float(np.clip(p0_clip + mde, 0.02, 0.98))
    es = float(proportion_effectsize(p1_clip, p0_clip))
    ratio = n_ontime / max(n_late, 1)
    power_engine = NormalIndPower()
    achieved = float(power_engine.power(effect_size=es, nobs1=n_late, alpha=alpha, ratio=ratio))
    req_n = int(np.ceil(power_engine.solve_power(effect_size=es, power=0.80, alpha=alpha, ratio=1.0)))
    return float(np.clip(achieved, 0.0, 1.0)), req_n


def bayesian_beta_binomial_lift(
    k_late: int,
    n_late: int,
    k_ontime: int,
    n_ontime: int,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.0,
    n_draws: int = 25000,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact conjugate Beta-Binomial posterior lift using pure numpy/scipy (zero PyMC)."""
    rng = np.random.default_rng(seed)
    a_late, b_late = alpha_prior + k_late, beta_prior + max(n_late - k_late, 0)
    a_on, b_on = alpha_prior + k_ontime, beta_prior + max(n_ontime - k_ontime, 0)

    draws_late = rng.beta(a_late, b_late, size=n_draws)
    draws_on = rng.beta(a_on, b_on, size=n_draws)
    diff = draws_late - draws_on

    ci_lo, ci_hi = np.percentile(diff, [2.5, 97.5])
    return {
        "posterior_mean_late": float(a_late / (a_late + b_late)),
        "posterior_mean_ontime": float(a_on / (a_on + b_on)),
        "posterior_mean_lift": float(diff.mean()),
        "bayesian_prob_positive": float((diff > 0).mean()),
        "ci_95_low": float(ci_lo),
        "ci_95_high": float(ci_hi),
        "alpha_late": float(a_late),
        "beta_late": float(b_late),
        "alpha_ontime": float(a_on),
        "beta_ontime": float(b_on),
    }


def run_synthetic_ground_truth_benchmark(seed: int = 101) -> Dict[str, float]:
    """Benchmark Naive diff-in-means vs. IPW/DR Causal estimator on known ground-truth DGP.

    Even if CausalPulse runs on real Kaggle Olist CSVs (where true tau* is unobserved),
    this controlled Monte Carlo benchmark proves why adjusting for storms/holidays beats
    naive correlation quantitatively on Mean Absolute Error (MAE).
    """
    rng = np.random.default_rng(seed)
    n = 6000
    w_rain = (rng.random(n) < 0.25).astype(float)
    w_holiday = (rng.random(n) < 0.12).astype(float)
    w_strike = (rng.random(n) < 0.06).astype(float)
    x_high_val = (rng.random(n) < 0.40).astype(float)

    # Confounded treatment assignment P(Late = 1 | W, X)
    logits_t = -1.6 + 1.55 * w_rain + 1.25 * w_holiday + 1.95 * w_strike + 0.35 * x_high_val
    p_t = 1.0 / (1.0 + np.exp(-logits_t))
    t_late = (rng.random(n) < p_t).astype(float)

    # Known heterogeneous true causal effect tau*(X)
    true_tau_i = 0.18 + 0.16 * x_high_val
    true_ate = float(true_tau_i.mean())

    # Confounded outcome: storms, holidays, and strike ALSO directly increase 1-star probability
    y_prob = np.clip(
        0.07 + 0.15 * w_rain + 0.12 * w_holiday + 0.18 * w_strike + 0.02 * x_high_val + true_tau_i * t_late,
        0.01,
        0.97,
    )
    y = (rng.random(n) < y_prob).astype(float)

    # 1. Naive difference in means
    naive_est = float(y[t_late == 1].mean() - y[t_late == 0].mean())

    # 2. Propensity-weighted IPW causal estimator controlling for (w_rain, w_holiday, w_strike, x_high_val)
    W = np.column_stack([w_rain, w_holiday, w_strike, x_high_val])
    ps_model = LogisticRegression(max_iter=500).fit(W, t_late)
    e_hat = np.clip(ps_model.predict_proba(W)[:, 1], 0.03, 0.97)
    ipw_est = float(np.mean(t_late * y / e_hat) - np.mean((1.0 - t_late) * y / (1.0 - e_hat)))

    # 3. Doubly-robust AIPW estimator (propensity + outcome adjustment)
    from sklearn.linear_model import LogisticRegression as OutcomeLR

    mu1_model = OutcomeLR(max_iter=500).fit(W[t_late == 1], y[t_late == 1])
    mu0_model = OutcomeLR(max_iter=500).fit(W[t_late == 0], y[t_late == 0])
    mu1_hat = mu1_model.predict_proba(W)[:, 1]
    mu0_hat = mu0_model.predict_proba(W)[:, 1]
    aipw_scores = (
        (mu1_hat - mu0_hat)
        + t_late * (y - mu1_hat) / e_hat
        - (1.0 - t_late) * (y - mu0_hat) / (1.0 - e_hat)
    )
    aipw_est = float(aipw_scores.mean())

    naive_mae = abs(naive_est - true_ate)
    ipw_mae = abs(ipw_est - true_ate)
    aipw_mae = abs(aipw_est - true_ate)
    mae_reduction_pct = ((naive_mae - aipw_mae) / max(naive_mae, 1e-6)) * 100.0

    return {
        "n_simulated": int(n),
        "true_ate": round(true_ate, 4),
        "naive_estimate": round(naive_est, 4),
        "ipw_estimate": round(ipw_est, 4),
        "aipw_causal_estimate": round(aipw_est, 4),
        "naive_mae": round(naive_mae, 4),
        "ipw_mae": round(ipw_mae, 4),
        "aipw_causal_mae": round(aipw_mae, 4),
        "mae_reduction_pct": round(mae_reduction_pct, 1),
    }


def run_m3(db_path: Path = DEFAULT_DB_PATH) -> List[FindingRecord]:
    """Execute M3 power screening, BH-FDR across 25+ slices, Bayesian lift, and MAE benchmark."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            """
            SELECT macro_region, category_group, is_late_delivery, is_1_star_review, review_score
            FROM mart_causal_panel
            """
        ).df()
    finally:
        con.close()

    # Screen all Region x Category slices (25-35 disjoint slices!)
    slice_rows = []
    for (region, cat), grp in df.groupby(["macro_region", "category_group"]):
        late = grp[grp["is_late_delivery"] == 1]["is_1_star_review"]
        ontime = grp[grp["is_late_delivery"] == 0]["is_1_star_review"]
        n_late, n_on = int(len(late)), int(len(ontime))
        if n_late < 5 or n_on < 5:
            continue
        k_late, k_on = int(late.sum()), int(ontime.sum())
        r_late, r_on = k_late / n_late, k_on / n_on
        lift = r_late - r_on

        # Two-proportion z-test
        try:
            _, p_val = proportions_ztest([k_late, k_on], [n_late, n_on])
            p_val = float(np.clip(p_val, 0.0, 1.0)) if np.isfinite(p_val) else 1.0
        except Exception:
            p_val = 1.0

        power_5pp, req_n = compute_slice_power(p0=r_on, n_late=n_late, n_ontime=n_on, mde=0.05)
        bayes = bayesian_beta_binomial_lift(k_late, n_late, k_on, n_on, n_draws=10000, seed=42)

        slice_rows.append(
            {
                "slice": f"{region} × {cat}",
                "macro_region": region,
                "category_group": cat,
                "n_total": n_late + n_on,
                "n_late": n_late,
                "n_ontime": n_on,
                "rate_ontime": round(r_on, 4),
                "rate_late": round(r_late, 4),
                "observed_lift": round(lift, 4),
                "p_value": p_val,
                "power_mde_5pp": round(power_5pp, 4),
                "req_n_per_group": req_n,
                "is_underpowered": bool(power_5pp < 0.80),
                "bayesian_prob_positive": round(bayes["bayesian_prob_positive"], 4),
                "bayes_ci_low": round(bayes["ci_95_low"], 4),
                "bayes_ci_high": round(bayes["ci_95_high"], 4),
            }
        )

    slices_df = pd.DataFrame(slice_rows).sort_values("p_value").reset_index(drop=True)
    # Apply Benjamini-Hochberg (default), Benjamini-Yekutieli, and Bonferroni
    passes_bh, q_bh, _, _ = multipletests(slices_df["p_value"], alpha=0.05, method="fdr_bh")
    passes_by, q_by, _, _ = multipletests(slices_df["p_value"], alpha=0.05, method="fdr_by")
    passes_bonf, _, _, _ = multipletests(slices_df["p_value"], alpha=0.05, method="bonferroni")

    slices_df["raw_p_sig"] = slices_df["p_value"] < 0.05
    slices_df["fdr_bh_q"] = np.round(q_bh, 6)
    slices_df["passes_fdr_bh"] = passes_bh.astype(bool)
    slices_df["fdr_by_q"] = np.round(q_by, 6)
    slices_df["passes_fdr_by"] = passes_by.astype(bool)
    slices_df["passes_bonferroni"] = passes_bonf.astype(bool)

    # Overall analytical Bayesian Beta-Binomial lift
    late_all = df[df["is_late_delivery"] == 1]["is_1_star_review"]
    on_all = df[df["is_late_delivery"] == 0]["is_1_star_review"]
    overall_bayes = bayesian_beta_binomial_lift(
        int(late_all.sum()), int(len(late_all)), int(on_all.sum()), int(len(on_all)), n_draws=30000
    )

    # Synthetic Ground-Truth Benchmark
    bench = run_synthetic_ground_truth_benchmark(seed=101)
    synth_gt_meta = json.loads(GROUND_TRUTH_PATH.read_text()) if GROUND_TRUTH_PATH.exists() else None

    n_slices = int(len(slices_df))
    n_raw_sig = int(slices_df["raw_p_sig"].sum())
    n_fdr_sig = int(slices_df["passes_fdr_bh"].sum())
    n_bonf_sig = int(slices_df["passes_bonferroni"].sum())
    n_underpowered = int(slices_df["is_underpowered"].sum())

    # Multi-MDE power sensitivity (+3pp, +5pp, +10pp)
    mde_sensitivity = []
    for mde_val in (0.03, 0.05, 0.10):
        powered = 0
        for row in slice_rows:
            pw, _ = compute_slice_power(p0=row["rate_ontime"], n_late=row["n_late"], n_ontime=row["n_ontime"], mde=mde_val)
            if pw >= 0.80:
                powered += 1
        mde_sensitivity.append(
            {
                "mde_pp": f"+{int(round(mde_val * 100))}pp",
                "mde": mde_val,
                "powered_slices": powered,
                "underpowered_slices": max(n_slices - powered, 0),
                "powered_pct": round((powered / max(n_slices, 1)) * 100.0, 1),
            }
        )

    # Save details for Streamlit Tab 3
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    details_payload: Dict[str, object] = {
        "summary": {
            "n_slices_tested": n_slices,
            "n_raw_p_lt_005": n_raw_sig,
            "n_fdr_bh_q_lt_005": n_fdr_sig,
            "n_fdr_by_q_lt_005": int(slices_df["passes_fdr_by"].sum()),
            "n_bonferroni_sig": n_bonf_sig,
            "n_underpowered_slices": n_underpowered,
            "mde_threshold": 0.05,
        },
        "mde_sensitivity": mde_sensitivity,
        "overall_bayesian": overall_bayes,
        "synthetic_benchmark": bench,
        "synthetic_dataset_ground_truth": synth_gt_meta,
        "slices": slices_df.to_dict(orient="records"),
    }
    (DETAILS_DIR / "m3_details.json").write_text(json.dumps(details_payload, indent=2), encoding="utf-8")

    # Emit 2 crisp findings: (1) Slice FDR + Bayesian Guardrail, (2) Synthetic Ground-Truth MAE Proof
    top_slice = slices_df.iloc[0]
    f_guardrail = FindingRecord(
        module="m3_stats_guardrails_fdr",
        business_question=(
            f"Across {n_slices} Region x Category slices, which late-delivery 1-star spikes survive "
            "Benjamini-Hochberg FDR (q < 0.05), fixed-MDE power checks, and analytical Bayesian lift?"
        ),
        method="Fixed-MDE Power + Benjamini-Hochberg FDR + Analytical Beta-Binomial Bayesian Lift",
        segment=f"All {n_slices} Region x Category Slices (Strongest: {top_slice['slice']})",
        external_context_controlled=["multiple_testing_fdr_bh", "fixed_mde_power_0.05"],
        naive_estimate=round(float(overall_bayes["posterior_mean_lift"]), 4),
        causal_estimate=None,
        ci_95=(round(overall_bayes["ci_95_low"], 4), round(overall_bayes["ci_95_high"], 4)),
        statistical_guardrail=StatisticalGuardrail(
            p_value=round(float(top_slice["p_value"]), 6),
            fdr_adjusted_q=round(float(top_slice["fdr_bh_q"]), 6),
            bayesian_prob_positive=round(float(overall_bayes["bayesian_prob_positive"]), 4),
        ),
        refutation_checks=RefutationChecks(),
        business_takeaway=(
            f"Screened {n_slices} disjoint Region x Category slices: {n_fdr_sig}/{n_slices} passed BH-FDR (q < 0.05) "
            f"vs. {n_raw_sig} under raw p < 0.05 and {n_bonf_sig} under Bonferroni; {n_underpowered} sparse slices were "
            f"flagged UNDERPOWERED (<80% power at +5pp MDE). Analytical Beta-Binomial posterior gives "
            f"P(lift > 0) = {overall_bayes['bayesian_prob_positive'] * 100:.2f}%."
        ),
    )

    f_bench = FindingRecord(
        module="m3_synthetic_benchmark",
        business_question=(
            "On a known-ground-truth confounded DGP (rain + holidays + strike), how much does "
            "context-adjusted causal estimation reduce ATE Mean Absolute Error (MAE) vs. naive correlation?"
        ),
        method="Known-Ground-Truth Monte Carlo DGP Benchmark (Naive vs. IPW/AIPW MAE)",
        segment="Synthetic Ground-Truth Benchmark (n=6,000, known tau*)",
        external_context_controlled=["daily_rain_shock", "is_national_holiday", "is_strike_window", "is_high_value"],
        naive_estimate=bench["naive_estimate"],
        causal_estimate=bench["aipw_causal_estimate"],
        ci_95=None,
        statistical_guardrail=StatisticalGuardrail(),
        refutation_checks=RefutationChecks(),
        business_takeaway=(
            f"Against known ground truth tau* = {bench['true_ate'] * 100:+.1f}pp, naive correlation estimated "
            f"{bench['naive_estimate'] * 100:+.1f}pp (MAE = {bench['naive_mae'] * 100:.2f}pp), whereas context-adjusted "
            f"AIPW recovered {bench['aipw_causal_estimate'] * 100:+.1f}pp (MAE = {bench['aipw_causal_mae'] * 100:.2f}pp) — "
            f"cutting estimation error by {bench['mae_reduction_pct']:.1f}%."
        ),
    )
    return [f_guardrail, f_bench]


def backfill_fdr_on_findings(findings: List[FindingRecord]) -> List[FindingRecord]:
    """Apply Benjamini-Hochberg FDR across causal findings that carry a p-value (Track 3 -> Track 4 handoff)."""
    idx_with_p = [
        i
        for i, f in enumerate(findings)
        if f.module.startswith("m4_") and f.statistical_guardrail.p_value is not None
    ]
    if len(idx_with_p) >= 2:
        pvals = [float(findings[i].statistical_guardrail.p_value) for i in idx_with_p]
        _, qvals, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
        for idx, qv in zip(idx_with_p, qvals):
            findings[idx].statistical_guardrail.fdr_adjusted_q = round(float(qv), 6)
    elif len(idx_with_p) == 1:
        idx = idx_with_p[0]
        if findings[idx].statistical_guardrail.fdr_adjusted_q is None:
            findings[idx].statistical_guardrail.fdr_adjusted_q = findings[idx].statistical_guardrail.p_value
    return findings


if __name__ == "__main__":
    res = run_m3()
    print(json.dumps([r.model_dump() for r in res], indent=2))
