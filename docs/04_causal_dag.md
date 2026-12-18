# Track 4 Spec: Domain Causal DAG, Identification Strategy & Refutation Suite

## 1. Approved Domain Causal DAG

![CausalPulse Domain Causal DAG](assets/causal_dag_track4.png)

## 2. Canonical DuckDB Column Classification Matrix

All Track 4 and Track 5 models read from the shared `mart_causal_panel` / `mart_uplift_features` views in `data/causalpulse.duckdb` (never raw CSVs directly) and keep monthly FRED macro series isolated inside `mart_daily_kpis` (Track 2) to prevent seasonal collinearity.

| DAG Role | Canonical DuckDB Column(s) | Inclusion Rule | Causal Rationale |
| :--- | :--- | :--- | :--- |
| **Treatment (`T`)** | `is_late_delivery` (`eta_error_days > 0`) | Primary exposure | Actionable SLA indicator; binary treatment for PSM, DoWhy, and CausalForestDML. |
| **Running Variable (`R`)** | `eta_error_days` (actual − estimated days) | RDD running var (`cutoff = 0`) | Enables local randomization check around promised delivery date (plus Day +2 cliff inspection). |
| **Outcome (`Y`)** | `is_1_star_review` (`review_score == 1`) | Target outcome | Captures acute customer dissatisfaction across Olist orders. |
| **External Confounders (`W_ext`)** | `daily_precip_mm`, `rolling_3day_rain_mm`, `seller_precip_mm`, `is_rain_shock`, `is_national_holiday`, `is_black_friday_window`, `is_strike_window` | **CONTROL** (backdoor set) | Weather, multi-day flooding buildup, holidays, and the May 2018 strike cause both late deliveries and frustrated reviews. |
| **Internal Confounders (`W_int`)** | `category_group`, `order_value_brl`, `is_high_value`, `freight_share`, `freight_ratio`, `customer_state`, `seller_state`, `is_interstate`, `distance_km`, `product_volume_cm3`, `promised_delivery_days`, `is_boleto` | **CONTROL** (pre-treatment) | Pre-treatment order and route attributes affecting both delay risk and buyer expectations. |
| **Mediators (`M`)** | `seller_dispatch_delay_days`, `carrier_transit_days`, delay severity (when `T` is binary), carrier delay notices | **DO NOT CONTROL** | Lie downstream on `T -> M -> Y`; conditioning blocks part of the true causal effect (kept strictly for Track 1 diagnostics). |
| **Colliders (`C`)** | Refunds, post-delivery cancellations, review comment text/length | **DO NOT CONTROL** | Caused by both `T` and `Y`; conditioning induces Berkson's selection bias. |
| **Unobserved (`U`)** | Seller stockout risk, local hub congestion | **Test via sensitivity checks** | Cannot be observed directly; bounded via refuters and sensitivity checks. |

## 3. Identification Estimators (`src/causal_inference/causal_engine.py`)
1. **1:1 Propensity Score Matching (PSM):** Caliper matching on `logit(e(W))` with `[0.05, 0.95]` overlap diagnostics and **pre- vs. post-match** SMD Love plot (target max post-match SMD `< 0.10`).
2. **Difference-in-Differences (DiD):** May 2018 strike impact comparing highway-exposed Southeast/South corridors vs. other regions controlling for weather/holidays (HC3 robust SE; emitted as `m4_causal_did_strike`).
3. **Sharp Regression Discontinuity (RDD):** Local linear discontinuity right at `eta_error_days = 0` (`±7` days primary window + `±5/±7/±10` bandwidth sensitivity + Day 0/+1/+2/+3 cliff summary; emitted as `m4_causal_rdd_did`).
4. **DoWhy Refuters:** Backdoor identification on a pure-Python `networkx.DiGraph` (zero `pygraphviz` dependency) + Placebo Treatment permutation refuter + Random Common Cause refuter.
5. **Cross-Module FDR Handoff:** Track 3's `backfill_fdr_on_findings` computes Benjamini–Hochberg `fdr_adjusted_q` across M4's p-values inside `run_poc.py`.
