-- M1 Upstream Mart: Canonical Order-Level Enriched View (Unified 11+ Parameter Build)
-- Solves classic Olist data quality pitfalls ONCE in SQL:
--   1. Aggregates multi-item orders to order grain (price, freight, box volume, item count, primary category & seller)
--   2. Deduplicates multiple reviews per order (takes latest review_creation_date)
--   3. Uses median geolocation zip_code_prefix lat/lon for both buyer & seller (Haversine distance_km)
--   4. Joins daily weather + 3-day rolling rainfall for ALL 27 Brazilian states (buyer AND seller hubs)
--   5. Separates seller_dispatch_delay_days vs. carrier_transit_days (diagnostic only; excluded in M4!)

CREATE OR REPLACE VIEW mart_orders_enriched AS
WITH items_agg AS (
    SELECT
        oi.order_id,
        COUNT(*) AS item_count,
        SUM(oi.price) AS items_price_brl,
        SUM(oi.freight_value) AS freight_value_brl,
        SUM(oi.price + oi.freight_value) AS order_value_brl,
        SUM(oi.freight_value) / NULLIF(SUM(oi.price), 0) AS freight_ratio,
        MAX(oi.shipping_limit_date) AS shipping_limit_date,
        ARG_MAX(oi.seller_id, oi.price) AS primary_seller_id,
        ARG_MAX(UPPER(TRIM(s.seller_state)), oi.price) AS seller_state,
        ARG_MAX(TRY_CAST(s.seller_zip_code_prefix AS BIGINT), oi.price) AS seller_zip_prefix,
        ARG_MAX(
            COALESCE(tr.product_category_name_english, p.product_category_name, 'other'),
            oi.price
        ) AS category_en,
        AVG(COALESCE(p.product_weight_g, 500.0)) AS avg_weight_g,
        SUM(
            COALESCE(
                TRY_CAST(p.product_length_cm AS DOUBLE)
                * TRY_CAST(p.product_height_cm AS DOUBLE)
                * TRY_CAST(p.product_width_cm AS DOUBLE),
                0.0
            )
        ) AS product_volume_cm3
    FROM raw_order_items oi
    LEFT JOIN raw_products p ON oi.product_id = p.product_id
    LEFT JOIN raw_category_translation tr ON p.product_category_name = tr.product_category_name
    LEFT JOIN raw_sellers s ON oi.seller_id = s.seller_id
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
        ARG_MAX(payment_type, payment_value) AS primary_payment_type
    FROM raw_order_payments
    GROUP BY order_id
),
geo_zip AS (
    SELECT
        TRY_CAST(geolocation_zip_code_prefix AS BIGINT) AS zip_prefix,
        MEDIAN(TRY_CAST(geolocation_lat AS DOUBLE)) AS lat,
        MEDIAN(TRY_CAST(geolocation_lng AS DOUBLE)) AS lon
    FROM raw_geolocation
    GROUP BY 1
),
state_weather AS (
    SELECT
        weather_date,
        state,
        AVG(precipitation_mm) AS state_precip_mm,
        AVG(rolling_3day_rain_mm) AS state_rolling_3day_rain_mm,
        AVG(temp_max_c) AS state_temp_max_c
    FROM ext_weather_daily
    GROUP BY weather_date, state
),
national_weather AS (
    SELECT
        weather_date,
        AVG(precipitation_mm) AS nat_precip_mm,
        AVG(rolling_3day_rain_mm) AS nat_rolling_3day_rain_mm,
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
    COALESCE(ia.seller_state, UPPER(TRIM(c.customer_state))) AS seller_state,
    CASE
        WHEN UPPER(TRIM(c.customer_state)) <> COALESCE(ia.seller_state, UPPER(TRIM(c.customer_state))) THEN 1
        ELSE 0
    END AS is_interstate,
    CASE UPPER(TRIM(c.customer_state))
        WHEN 'SP' THEN 'Southeast' WHEN 'RJ' THEN 'Southeast' WHEN 'MG' THEN 'Southeast' WHEN 'ES' THEN 'Southeast'
        WHEN 'PR' THEN 'South' WHEN 'RS' THEN 'South' WHEN 'SC' THEN 'South'
        WHEN 'BA' THEN 'Northeast' WHEN 'CE' THEN 'Northeast' WHEN 'PE' THEN 'Northeast'
        WHEN 'MA' THEN 'Northeast' WHEN 'PB' THEN 'Northeast' WHEN 'RN' THEN 'Northeast'
        WHEN 'AL' THEN 'Northeast' WHEN 'PI' THEN 'Northeast' WHEN 'SE' THEN 'Northeast'
        WHEN 'DF' THEN 'Center-West' WHEN 'GO' THEN 'Center-West' WHEN 'MT' THEN 'Center-West' WHEN 'MS' THEN 'Center-West'
        ELSE 'North'
    END AS macro_region,
    COALESCE(bg.lat, -23.5505) AS customer_lat,
    COALESCE(bg.lon, -46.6333) AS customer_lon,
    CASE
        WHEN bg.lat IS NOT NULL AND sg.lat IS NOT NULL THEN
            ROUND(
                2 * 6371.0 * ASIN(
                    LEAST(
                        1.0,
                        SQRT(
                            POWER(SIN(RADIANS(bg.lat - sg.lat) / 2.0), 2)
                            + COS(RADIANS(sg.lat)) * COS(RADIANS(bg.lat))
                            * POWER(SIN(RADIANS(bg.lon - sg.lon) / 2.0), 2)
                        )
                    )
                ),
                1
            )
        ELSE NULL
    END AS distance_km,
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
    -- Track 1 Diagnostics: Seller dispatch vs. Carrier transit (mediators — EXCLUDED from M4 controls!)
    CASE
        WHEN o.order_delivered_carrier_date IS NOT NULL AND ia.shipping_limit_date IS NOT NULL THEN
            DATE_DIFF('day', CAST(ia.shipping_limit_date AS DATE), CAST(o.order_delivered_carrier_date AS DATE))
        ELSE NULL
    END AS seller_dispatch_delay_days,
    CASE
        WHEN o.order_delivered_carrier_date IS NOT NULL THEN
            DATE_DIFF('day', CAST(o.order_delivered_carrier_date AS DATE), CAST(o.order_delivered_customer_date AS DATE))
        ELSE NULL
    END AS carrier_transit_days,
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
    COALESCE(ia.freight_ratio, 0.0) AS freight_ratio,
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
    ia.product_volume_cm3,
    COALESCE(pa.total_payment_brl, ia.order_value_brl) AS total_payment_brl,
    COALESCE(pa.max_installments, 1) AS max_installments,
    COALESCE(pa.primary_payment_type, 'credit_card') AS payment_type,
    CASE WHEN COALESCE(pa.primary_payment_type, 'credit_card') = 'boleto' THEN 1 ELSE 0 END AS is_boleto,
    r.review_score,
    CASE WHEN r.review_score = 1 THEN 1 ELSE 0 END AS is_1_star_review,
    CASE WHEN r.review_score <= 2 THEN 1 ELSE 0 END AS is_low_review,
    -- Daily external confounders (City -> State -> National fallback across all 27 states)
    COALESCE(wc.precipitation_mm, ws.state_precip_mm, wn.nat_precip_mm, 0.0) AS daily_precip_mm,
    COALESCE(wc.precipitation_mm, ws.state_precip_mm, wn.nat_precip_mm, 0.0) AS buyer_precip_mm,
    COALESCE(sws.state_precip_mm, wn.nat_precip_mm, 0.0) AS seller_precip_mm,
    COALESCE(wc.rolling_3day_rain_mm, ws.state_rolling_3day_rain_mm, wn.nat_rolling_3day_rain_mm, 0.0) AS rolling_3day_rain_mm,
    COALESCE(sws.state_rolling_3day_rain_mm, wn.nat_rolling_3day_rain_mm, 0.0) AS seller_rolling_3day_rain_mm,
    COALESCE(wc.temp_max_c, ws.state_temp_max_c, wn.nat_temp_max_c, 25.0) AS daily_temp_max_c,
    CASE WHEN COALESCE(wc.precipitation_mm, ws.state_precip_mm, wn.nat_precip_mm, 0.0) >= 15.0 THEN 1 ELSE 0 END AS is_rain_shock,
    COALESCE(h.is_national_holiday, 0) AS is_national_holiday,
    COALESCE(h.is_black_friday_window, 0) AS is_black_friday_window,
    COALESCE(h.is_strike_window, 0) AS is_strike_window,
    CASE
        WHEN CAST(o.order_purchase_timestamp AS DATE) BETWEEN DATE '2018-02-01' AND DATE '2018-03-31' THEN 1
        ELSE 0
    END AS is_correios_crisis_window,
    COALESCE(h.event_name, 'regular_day') AS event_name
FROM raw_orders o
INNER JOIN items_agg ia ON o.order_id = ia.order_id
INNER JOIN reviews_dedup r ON o.order_id = r.order_id AND r.rn = 1
INNER JOIN raw_customers c ON o.customer_id = c.customer_id
LEFT JOIN payments_agg pa ON o.order_id = pa.order_id
LEFT JOIN geo_zip bg ON TRY_CAST(c.customer_zip_code_prefix AS BIGINT) = bg.zip_prefix
LEFT JOIN geo_zip sg ON ia.seller_zip_prefix = sg.zip_prefix
LEFT JOIN ext_weather_daily wc
    ON CAST(o.order_purchase_timestamp AS DATE) = wc.weather_date
   AND LOWER(TRIM(c.customer_city)) = wc.city
LEFT JOIN state_weather ws
    ON CAST(o.order_purchase_timestamp AS DATE) = ws.weather_date
   AND UPPER(TRIM(c.customer_state)) = ws.state
LEFT JOIN state_weather sws
    ON CAST(o.order_purchase_timestamp AS DATE) = sws.weather_date
   AND ia.seller_state = sws.state
LEFT JOIN national_weather wn
    ON CAST(o.order_purchase_timestamp AS DATE) = wn.weather_date
LEFT JOIN ext_holidays_br h
    ON CAST(o.order_purchase_timestamp AS DATE) = h.calendar_date
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_estimated_delivery_date IS NOT NULL;
