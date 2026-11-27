-- M1 Upstream Mart: Canonical Order-Level Enriched View
-- Solves classic Olist data quality pitfalls ONCE in SQL:
--   1. Aggregates multi-item orders to order grain (price, freight, item count, primary category)
--   2. Deduplicates multiple reviews per order (takes latest review_creation_date)
--   3. Aggregates geolocation zip_code_prefix to mean lat/lon (prevents row fan-out)
--   4. Joins daily city weather (Open-Meteo) & holiday/strike flags (Nager.Date + event calendar)

CREATE OR REPLACE VIEW mart_orders_enriched AS
WITH items_agg AS (
    SELECT
        oi.order_id,
        COUNT(*) AS item_count,
        SUM(oi.price) AS items_price_brl,
        SUM(oi.freight_value) AS freight_value_brl,
        SUM(oi.price + oi.freight_value) AS order_value_brl,
        MIN(oi.seller_id) AS primary_seller_id,
        COALESCE(
            MAX(COALESCE(tr.product_category_name_english, p.product_category_name)),
            'other'
        ) AS category_en,
        AVG(COALESCE(p.product_weight_g, 500.0)) AS avg_weight_g
    FROM raw_order_items oi
    LEFT JOIN raw_products p ON oi.product_id = p.product_id
    LEFT JOIN raw_category_translation tr ON p.product_category_name = tr.product_category_name
    GROUP BY oi.order_id
),
reviews_dedup AS (
    SELECT
        order_id,
        review_score,
        review_creation_date,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY review_creation_date DESC, review_id DESC
        ) AS rn
    FROM raw_order_reviews
    WHERE review_score IS NOT NULL
),
payments_agg AS (
    SELECT
        order_id,
        SUM(payment_value) AS total_payment_brl,
        MAX(payment_installments) AS max_installments,
        FIRST(payment_type) AS primary_payment_type
    FROM raw_order_payments
    GROUP BY order_id
),
geo_zip AS (
    SELECT
        geolocation_zip_code_prefix AS zip_prefix,
        AVG(geolocation_lat) AS lat,
        AVG(geolocation_lng) AS lon
    FROM raw_geolocation
    GROUP BY geolocation_zip_code_prefix
),
state_weather AS (
    SELECT
        weather_date,
        state,
        AVG(precipitation_mm) AS state_precip_mm,
        AVG(temp_max_c) AS state_temp_max_c
    FROM ext_weather_daily
    GROUP BY weather_date, state
),
national_weather AS (
    SELECT
        weather_date,
        AVG(precipitation_mm) AS nat_precip_mm,
        AVG(temp_max_c) AS nat_temp_max_c
    FROM ext_weather_daily
    GROUP BY weather_date
)
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    LOWER(TRIM(c.customer_city)) AS customer_city,
    UPPER(TRIM(c.customer_state)) AS customer_state,
    CASE UPPER(TRIM(c.customer_state))
        WHEN 'SP' THEN 'Southeast' WHEN 'RJ' THEN 'Southeast' WHEN 'MG' THEN 'Southeast' WHEN 'ES' THEN 'Southeast'
        WHEN 'PR' THEN 'South' WHEN 'RS' THEN 'South' WHEN 'SC' THEN 'South'
        WHEN 'BA' THEN 'Northeast' WHEN 'CE' THEN 'Northeast' WHEN 'PE' THEN 'Northeast'
        WHEN 'MA' THEN 'Northeast' WHEN 'PB' THEN 'Northeast' WHEN 'RN' THEN 'Northeast'
        WHEN 'AL' THEN 'Northeast' WHEN 'PI' THEN 'Northeast' WHEN 'SE' THEN 'Northeast'
        WHEN 'DF' THEN 'Center-West' WHEN 'GO' THEN 'Center-West' WHEN 'MT' THEN 'Center-West' WHEN 'MS' THEN 'Center-West'
        ELSE 'North'
    END AS macro_region,
    COALESCE(gz.lat, -23.5505) AS customer_lat,
    COALESCE(gz.lon, -46.6333) AS customer_lon,
    CAST(o.order_purchase_timestamp AS TIMESTAMP) AS order_purchase_ts,
    CAST(o.order_purchase_timestamp AS DATE) AS order_date,
    STRFTIME(CAST(o.order_purchase_timestamp AS DATE), '%Y-%m') AS order_month,
    EXTRACT(DOW FROM CAST(o.order_purchase_timestamp AS DATE)) AS day_of_week,
    CASE WHEN EXTRACT(DOW FROM CAST(o.order_purchase_timestamp AS DATE)) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
    CAST(o.order_delivered_customer_date AS TIMESTAMP) AS delivered_ts,
    CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS estimated_delivery_ts,
    DATE_DIFF(
        'day',
        CAST(o.order_purchase_timestamp AS DATE),
        CAST(o.order_delivered_customer_date AS DATE)
    ) AS actual_delivery_days,
    DATE_DIFF(
        'day',
        CAST(o.order_purchase_timestamp AS DATE),
        CAST(o.order_estimated_delivery_date AS DATE)
    ) AS promised_delivery_days,
    -- RDD Running Variable: > 0 means delivered AFTER promised ETA
    DATE_DIFF(
        'day',
        CAST(o.order_estimated_delivery_date AS DATE),
        CAST(o.order_delivered_customer_date AS DATE)
    ) AS eta_error_days,
    CASE
        WHEN DATE_DIFF('day', CAST(o.order_estimated_delivery_date AS DATE), CAST(o.order_delivered_customer_date AS DATE)) > 0
        THEN 1 ELSE 0
    END AS is_late_delivery,
    ia.item_count,
    ia.items_price_brl,
    ia.freight_value_brl,
    ia.order_value_brl,
    CASE WHEN ia.order_value_brl > 150.0 THEN 'High Value (>R$150)' ELSE 'Standard (<=R$150)' END AS value_tier,
    CASE WHEN ia.order_value_brl > 150.0 THEN 1 ELSE 0 END AS is_high_value,
    ia.category_en,
    CASE
        WHEN ia.category_en IN (
            'bed_bath_table', 'health_beauty', 'sports_leisure',
            'computers_accessories', 'furniture_decor', 'electronics'
        ) THEN ia.category_en
        ELSE 'other'
    END AS category_group,
    ia.avg_weight_g,
    COALESCE(pa.total_payment_brl, ia.order_value_brl) AS total_payment_brl,
    COALESCE(pa.max_installments, 1) AS max_installments,
    COALESCE(pa.primary_payment_type, 'credit_card') AS payment_type,
    r.review_score,
    CASE WHEN r.review_score = 1 THEN 1 ELSE 0 END AS is_1_star_review,
    CASE WHEN r.review_score <= 2 THEN 1 ELSE 0 END AS is_low_review,
    -- Daily external confounders (City -> State -> National fallback so zero NULLs)
    COALESCE(wc.precipitation_mm, ws.state_precip_mm, wn.nat_precip_mm, 0.0) AS daily_precip_mm,
    COALESCE(wc.temp_max_c, ws.state_temp_max_c, wn.nat_temp_max_c, 25.0) AS daily_temp_max_c,
    CASE WHEN COALESCE(wc.precipitation_mm, ws.state_precip_mm, wn.nat_precip_mm, 0.0) >= 15.0 THEN 1 ELSE 0 END AS is_rain_shock,
    COALESCE(h.is_national_holiday, 0) AS is_national_holiday,
    COALESCE(h.is_black_friday_window, 0) AS is_black_friday_window,
    COALESCE(h.is_strike_window, 0) AS is_strike_window,
    COALESCE(h.event_name, 'regular_day') AS event_name
FROM raw_orders o
INNER JOIN items_agg ia ON o.order_id = ia.order_id
INNER JOIN reviews_dedup r ON o.order_id = r.order_id AND r.rn = 1
INNER JOIN raw_customers c ON o.customer_id = c.customer_id
LEFT JOIN payments_agg pa ON o.order_id = pa.order_id
LEFT JOIN geo_zip gz ON c.customer_zip_code_prefix = gz.zip_prefix
LEFT JOIN ext_weather_daily wc
    ON CAST(o.order_purchase_timestamp AS DATE) = wc.weather_date
   AND LOWER(TRIM(c.customer_city)) = wc.city
LEFT JOIN state_weather ws
    ON CAST(o.order_purchase_timestamp AS DATE) = ws.weather_date
   AND UPPER(TRIM(c.customer_state)) = ws.state
LEFT JOIN national_weather wn
    ON CAST(o.order_purchase_timestamp AS DATE) = wn.weather_date
LEFT JOIN ext_holidays_br h
    ON CAST(o.order_purchase_timestamp AS DATE) = h.calendar_date
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_estimated_delivery_date IS NOT NULL;
