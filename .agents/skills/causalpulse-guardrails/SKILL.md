---
name: causalpulse-guardrails
description: Enforces CausalPulse architecture rules, DuckDB view usage, 11-key JSON output contract, and causal confounder rules. Use when writing or reviewing any module in src/, sql/, or app/.
---
# CausalPulse Engineering & Analytical Guardrails

1. **Never read raw CSVs in analytical modules**: Always query the shared DuckDB SQL views (`data/causalpulse.duckdb` built from `sql/`).
2. **Macro vs. Daily Confounders**: Use daily weather (`daily_precip_mm`, `is_rain_shock`) and holiday/strike flags (`is_national_holiday`, `is_black_friday_window`, `is_strike_window`) as order-level causal confounders; keep monthly FRED macro series strictly in time-series forecasting (Track 2) and executive context to avoid seasonal collinearity.
3. **DAG Hygiene**: Never condition on post-treatment mediators (e.g. `customer_support_ticket`) or colliders (e.g. `order_refunded`) in PSM, DiD, DoWhy, or DML models.
4. **JSON Output Contract**: Every analytical module (M1–M5) must emit schema-validated records matching the exact 11-key contract in `src/common/schema.py` (`module`, `business_question`, `method`, `segment`, `external_context_controlled`, `naive_estimate`, `causal_estimate`, `ci_95`, `statistical_guardrail`, `refutation_checks`, `business_takeaway`).
5. **Statistical Rigor**: Always compute power against a fixed business MDE (never circular post-hoc observed power), apply Benjamini–Hochberg FDR (`q < 0.05`) across multi-slice screens, and use pure `scipy`/`numpy` analytical Bayesian lift (no `PyMC`).
6. **Zero Raw Data or Secrets in Git**: Never commit `.csv`, `.zip`, `.duckdb`, or `.env` files. Only small offline external fallback Parquets under `data/external_cache/` belong in Git.
7. **LLM Grounding**: Restrict M6 Executive Brief narration strictly to verified metrics in `outputs/findings.json` with inline module citations; label untested ideas as `Candidate Hypothesis`.
