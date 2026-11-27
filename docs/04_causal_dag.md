# Track 4 Spec: Domain Causal DAG, Identification Strategy & Refutation Suite

## 1. Variable Classification (Approved Domain Causal DAG)
- **Treatment (`T`):** `is_late_delivery` (`eta_error_days > 0`)
- **Outcome (`Y`):** `is_1_star_review` (`review_score == 1`)
- **Daily Confounders (`W` — MUST control):** `daily_precip_mm`, `is_rain_shock`, `is_national_holiday`, `is_black_friday_window`, `is_strike_window`, `is_high_value`, `freight_share`, `promised_delivery_days`
- **Mediators (EXCLUDED):** `customer_support_ticket` (lies on `T -> M -> Y`)
- **Colliders (EXCLUDED):** `order_refunded` (caused by both `T` and `Y`)
- **Monthly FRED Macro (EXCLUDED from order-level matching):** Reserved for Track 2 forecasting to avoid seasonal collinearity.

## 2. Identification Estimators (`src/causal_inference/causal_engine.py`)
1. **1:1 Propensity Score Matching (PSM):** Caliper matching on `logit(e(W))` with common-support trim (`[0.05, 0.95]`) and pre/post SMD Love plot (target max SMD `< 0.10`).
2. **Difference-in-Differences (DiD):** May 2018 strike impact comparing highway-exposed Southeast/South corridors vs. other regions controlling for weather/holidays.
3. **Sharp Regression Discontinuity (RDD):** Local linear discontinuity right at `eta_error_days = 0` (`[-7, +7]` day window).
4. **DoWhy Refuters:** Placebo Treatment permutation refuter + Random Common Cause refuter.

## 3. Full-Solution Expansion Checklist
- [ ] Add exploratory causal discovery (`causal-learn` PC / LiNGAM) cross-check.
- [ ] Add DiD pre-trend event-study leads/lags & RDD bandwidth / McCrary density checks.
- [ ] Add unobserved-confounder sensitivity bounds & write `memos/m4_causal_inference.md`.
