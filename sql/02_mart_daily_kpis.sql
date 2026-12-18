-- M2 Upstream Mart: Daily KPI Time Series + Buyer/Seller Weather + 3-Day Rolling Rain + Monthly FRED Macro
-- NOTE: Monthly FRED macroeconomic indicators live ONLY here (time-series forecasting &
-- executive context), never in order-level PSM/DML matching, to avoid seasonal collinearity.

CREATE OR REPLACE VIEW mart_daily_kpis AS
WITH daily_orders AS (
    SELECT
        order_date,
        COUNT(*) AS orders_count,
        SUM(order_value_brl) AS gmv_brl,
        AVG(order_value_brl) AS aov_brl,
        AVG(review_score) AS avg_review_score,
        AVG(CAST(is_1_star_review AS DOUBLE)) AS one_star_rate,
        AVG(CAST(is_late_delivery AS DOUBLE)) AS late_delivery_rate,
        AVG(CAST(eta_error_days AS DOUBLE)) AS avg_eta_error_days,
        AVG(CAST(promised_delivery_days AS DOUBLE)) AS avg_promised_delivery_days,
        AVG(CAST(actual_delivery_days AS DOUBLE)) AS avg_actual_delivery_days,
        AVG(CAST(seller_dispatch_delay_days AS DOUBLE)) AS avg_seller_dispatch_delay_days,
        AVG(CAST(carrier_transit_days AS DOUBLE)) AS avg_carrier_transit_days,
        AVG(CAST(distance_km AS DOUBLE)) AS avg_distance_km,
        AVG(daily_precip_mm) AS avg_precip_mm,
        AVG(seller_precip_mm) AS avg_seller_precip_mm,
        AVG(rolling_3day_rain_mm) AS avg_rolling_3day_rain_mm,
        AVG(daily_temp_max_c) AS avg_temp_max_c,
        AVG(CAST(is_rain_shock AS DOUBLE)) AS rain_shock_share,
        MAX(is_rain_shock) AS any_rain_shock,
        MAX(is_national_holiday) AS is_national_holiday,
        MAX(is_black_friday_window) AS is_black_friday_window,
        MAX(is_strike_window) AS is_strike_window
    FROM mart_orders_enriched
    GROUP BY order_date
)
SELECT
    d.order_date,
    d.orders_count,
    d.gmv_brl,
    d.aov_brl,
    d.avg_review_score,
    d.one_star_rate,
    d.late_delivery_rate,
    d.avg_eta_error_days,
    d.avg_promised_delivery_days,
    d.avg_actual_delivery_days,
    d.avg_seller_dispatch_delay_days,
    d.avg_carrier_transit_days,
    d.avg_distance_km,
    d.avg_precip_mm,
    d.avg_seller_precip_mm,
    d.avg_rolling_3day_rain_mm,
    d.avg_temp_max_c,
    d.rain_shock_share,
    d.any_rain_shock,
    d.is_national_holiday,
    d.is_black_friday_window,
    d.is_strike_window,
    m.usd_brl_rate,
    m.br_cpi_index,
    m.br_consumer_confidence
FROM daily_orders d
LEFT JOIN ext_macro_br m
    ON STRFTIME(d.order_date, '%Y-%m') = m.year_month
ORDER BY d.order_date;
