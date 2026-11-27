# Track 1 Spec: Olist Schema, External API Join Keys & DuckDB Marts

## 1. Anchor Dataset (Olist Brazilian E-Commerce, 2016–2018)
- Source: [Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (9 CSVs dropped into `data/raw/`, `.gitignore`d).
- Zero-config fallback: `data/generate_sample.py` emits all 9 identical CSV schemas into `data/synthetic/`.

## 2. Olist Data Quality Rules Enforced in SQL (`sql/01_mart_orders_enriched.sql`)
1. **Multi-item orders:** Aggregated to 1 row per `order_id` (`SUM(price)`, `SUM(freight_value)`, `COUNT(*)`).
2. **Duplicate reviews:** Deduplicated per `order_id` using `ROW_NUMBER()` keeping the latest `review_creation_date`.
3. **Geolocation fan-out:** Averaged `geolocation_lat` and `geolocation_lng` per `geolocation_zip_code_prefix` before joining.

## 3. External Context Join Keys
- **Weather (Open-Meteo Archive API):** Joined on `(order_date = weather_date, customer_city = city)` with automatic State -> National daily fallback so zero rows drop.
- **Holidays & Shocks (Nager.Date BR + Event Calendar):** Joined on `order_date = calendar_date` (`is_national_holiday`, `is_black_friday_window`, `is_strike_window`).
- **Macro (FRED CSVs `DEXBZUS`, `BRACPIALLMINMEI`, `CSCICP02BRM460S`):** Joined strictly in `sql/02_mart_daily_kpis.sql` on `year_month` (never in order-level PSM/DML).

## 4. Full-Solution Expansion Checklist
- [ ] Expand Open-Meteo coordinates from top 10 to top 50 Brazilian municipalities.
- [ ] Add automated missingness & duplicate-key audit table (`outputs/data_quality_audit.json`).
- [ ] Write 1-page analytical memo (`memos/m1_data_and_kpi_decomp.md`).
