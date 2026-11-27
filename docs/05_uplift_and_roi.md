# Track 5 Spec: Causal ML Feature Set, Honest CATE & Targeting ROI Formula

## 1. Leakage-Free Feature Matrix (`sql/04_mart_uplift_features.sql`)
- **Effect Modifiers (`X` — strictly pre-delivery):** `log_order_value`, `is_high_value`, `is_electronics_cat`, `freight_share`, `log_weight_g`, `promised_delivery_days`, `is_southeast`, `is_northeast`, `is_south`.
- **Confounders (`W` — daily external):** `daily_precip_mm`, `is_rain_shock`, `is_national_holiday`, `is_black_friday_window`, `is_strike_window`, `is_weekend`.
- **Leakage Guardrail:** Strict 70/30 out-of-sample split + cross-fitted honest `EconML` `CausalForestDML`.

## 2. Targeting ROI Economics (`src/causal_ml/uplift_engine.py`)
- Proactive carrier SLA-expedite cost: `R$18 / targeted order`
- Late-delivery prevention efficiency: `65%`
- Retained customer LTV saved per prevented 1-star review: `1.40 x order_value_brl`
- Expected Net Value per order: `P(late | X, W) * 0.65 * max(CATE(X), 0) * 1.40 * order_value_brl - 18.0`

## 3. Full-Solution Expansion Checklist
- [ ] Compare `LinearDML` vs. `CausalForestDML` using out-of-sample Qini / AUUC curves.
- [ ] Add SHAP interaction analysis on CATE predictions.
- [ ] Write 1-page analytical memo (`memos/m5_causal_ml_uplift.md`).
