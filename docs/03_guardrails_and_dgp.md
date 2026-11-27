# Track 3 Spec: Statistical Guardrails, Bayesian Lift & Synthetic Ground-Truth DGP

## 1. Pre-Registered Slice Grid (Pre-hoc Design)
- **Disjoint slice grid:** 5 official IBGE Brazilian macro-regions (`Southeast`, `South`, `Northeast`, `Center-West`, `North`) × 7 canonical product category groups (`bed_bath_table`, `health_beauty`, `sports_leisure`, `computers_accessories`, `furniture_decor`, `electronics`, `other`) = **up to 35 disjoint Region × Category slices**.
- Every delivered order maps to **exactly one** slice (independent groups → standard Benjamini–Hochberg FDR is mathematically valid).

## 2. Statistical Guardrail Rules (`src/stats_guardrails/guardrails.py`)
1. **Fixed-MDE Statistical Power (`NormalIndPower`):**
   - Fixed business Minimum Detectable Effect: **MDE = +5pp (`+0.05`)**, `alpha = 0.05`, target **Power ≥ 80% (`beta <= 0.20`)**.
   - Never compute circular post-hoc observed power from noisy observed lifts; flag slices with `< 80%` power at `+5pp` as `UNDERPOWERED` rather than "No Effect".
2. **Multiple Hypothesis Testing Control:**
   - Default: **Benjamini–Hochberg FDR (`q < 0.05`)** via step-up adjusted `q`-values (`statsmodels.stats.multitest.multipletests(..., method="fdr_bh")`).
   - Sensitivity comparison: **Benjamini–Yekutieli (`fdr_by`)** for arbitrary/negative correlation robustness + **Bonferroni** (FWER) to highlight power preserved by FDR.
3. **Fast Analytical Bayesian Lift (`scipy`/`numpy`, zero `PyMC`):**
   - Binary outcome (`is_1_star_review`): Exact conjugate **Beta–Binomial** model with flat prior `Beta(1, 1)` -> exact posteriors `Beta(1 + k, 1 + n - k)` for Late vs. On-Time orders.
   - Vectorized `numpy` sampling outputs exact `P(lift > 0)` and 95% credible intervals in milliseconds.

## 3. Known-Ground-Truth Synthetic DGP (`data/generate_sample.py` & `guardrails.py`)
- External confounders (`W`): `daily_precip_mm`, `is_rain_shock`, `is_national_holiday`, `is_black_friday_window`, `is_strike_window`.
- Confounded treatment: Storms, holidays, Black Friday, and the May 2018 strike raise `eta_error_days` and `P(is_late_delivery = 1)`.
- Heterogeneous true causal effect on `P(1-star review)`:
  `tau*(X) = 0.16 + 0.18 * is_high_value + 0.08 * is_electronics_cat + 0.04 * is_southeast`
- Direct confounding effect: `W` directly raises baseline 1-star risk even among on-time orders, ensuring Naive diff-in-means overstates internal blame unless confounders are controlled.
- Benchmark metric: **Mean Absolute Error** `MAE = |tau_hat - tau*|` comparing Naive correlation vs. IPW & Doubly-Robust AIPW.

## 4. Full-Solution Expansion Checklist
- [ ] Add Normal-Normal conjugate Bayesian lift for continuous KPIs (`review_score`, `order_value_brl`).
- [ ] Plug Track 4 (PSM/DiD) and Track 5 (`LinearDML`/`CausalForestDML`) into the synthetic DGP leaderboard for ATE & CATE MAE.
- [ ] Write 1-page analytical memo (`memos/m3_statistical_guardrails.md`).
