-- M3 & M4 Upstream Mart: Clean Order-Level Causal Panel
-- DAG Guardrail: Includes ONLY Treatment (T), Outcome (Y), Pre-Treatment Covariates (X),
-- and Daily External Confounders (W). Explicitly excludes post-treatment mediators/colliders
-- (seller_dispatch_delay_days, carrier_transit_days, refunds, review text) and monthly FRED
-- macro series to protect causal identification.

CREATE OR REPLACE VIEW mart_causal_panel AS
SELECT
    order_id,
    order_date,
    order_month,
    macro_region,
    customer_state,
    seller_state,
    is_interstate,
    customer_city,
    category_group,
    value_tier,
    payment_type,
    is_boleto,
    -- Treatment (T) & RDD running variable
    is_late_delivery,
    eta_error_days,
    -- Outcome (Y)
    is_1_star_review,
    review_score,
    -- Daily External Confounders (W)
    daily_precip_mm,
    seller_precip_mm,
    rolling_3day_rain_mm,
    daily_temp_max_c,
    is_rain_shock,
    is_national_holiday,
    is_black_friday_window,
    is_strike_window,
    -- Pre-Treatment Order & Route Covariates (X)
    order_value_brl,
    freight_value_brl,
    freight_value_brl / NULLIF(order_value_brl, 0) AS freight_share,
    freight_ratio,
    is_high_value,
    item_count,
    avg_weight_g,
    product_volume_cm3,
    COALESCE(distance_km, 500.0) AS distance_km,
    promised_delivery_days,
    max_installments,
    is_weekend,
    -- Strike DiD helper: Southeast & South corridors were disproportionately hit by highway blockades
    CASE WHEN macro_region IN ('Southeast', 'South') THEN 1 ELSE 0 END AS is_strike_exposed_region,
    CASE WHEN order_date >= DATE '2018-05-21' AND order_date <= DATE '2018-06-07' THEN 1 ELSE 0 END AS is_strike_post_period
FROM mart_orders_enriched
WHERE order_value_brl > 0;
