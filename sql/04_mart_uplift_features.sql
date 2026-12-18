-- M5 Upstream Mart: Clean Numeric Feature Matrix for EconML CausalForestDML
-- Strictly pre-treatment features (X) + daily confounders (W) to prevent target leakage.

CREATE OR REPLACE VIEW mart_uplift_features AS
SELECT
    order_id,
    order_date,
    macro_region,
    category_group,
    value_tier,
    -- Treatment (T) and Outcome (Y)
    is_late_delivery AS T_late,
    is_1_star_review AS Y_one_star,
    -- Effect Modifiers / Pre-Treatment Features (X)
    order_value_brl,
    LOG(1.0 + order_value_brl) AS log_order_value,
    freight_share,
    is_high_value,
    item_count,
    LOG(1.0 + avg_weight_g) AS log_weight_g,
    LOG(1.0 + GREATEST(distance_km, 0.0)) AS log_distance_km,
    distance_km,
    is_interstate,
    is_boleto,
    promised_delivery_days,
    max_installments,
    CASE WHEN category_group IN ('electronics', 'computers_accessories') THEN 1 ELSE 0 END AS is_electronics_cat,
    CASE WHEN macro_region = 'Southeast' THEN 1 ELSE 0 END AS is_southeast,
    CASE WHEN macro_region = 'Northeast' THEN 1 ELSE 0 END AS is_northeast,
    CASE WHEN macro_region = 'South' THEN 1 ELSE 0 END AS is_south,
    -- Daily External Confounders (W)
    daily_precip_mm,
    seller_precip_mm,
    rolling_3day_rain_mm,
    is_rain_shock,
    is_national_holiday,
    is_black_friday_window,
    is_strike_window,
    is_weekend
FROM mart_causal_panel;
