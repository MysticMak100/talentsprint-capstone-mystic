"""Zero-config synthetic Olist Brazilian E-Commerce dataset generator with known ground truth.

Owner: Track 3 (Statistical Guardrails, Bayesian Inference & Synthetic Benchmarks)

Generates all 9 canonical Kaggle Olist CSV tables under `data/synthetic/` so the PoC runs
out-of-the-box without manual downloads AND yields a known-ground-truth benchmark (`tau*`)
proving causal estimators beat naive correlation under real-world confounding:
  - Daily heavy rainstorms (increase late deliveries AND directly worsen customer frustration)
  - Brazilian public holidays & Black Friday surge (volume spikes + shipping congestion)
  - May 21-31, 2018 Brazil truckers' strike (sharp structural break concentrated in South/Southeast)
  - Heterogeneous treatment effects (CATE): late delivery hurts High-Value (>R$150) &
    Electronics orders significantly more than low-value standard orders
  - Sharp discontinuity at `eta_error_days = 0` to exercise Regression Discontinuity (RDD)

TODO(full-solution — Track 3):
  - Parameterize confounding strength & non-linear CATE functions so Track 4 (PSM/DiD) and
    Track 5 (LinearDML/CausalForestDML) can be benchmarked across multiple DGP regimes.
  - Add multi-item orders and duplicate review rows to stress-test Track 1's SQL deduplication.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from data.fetch_external import fetch_all_external
from src.common.config import (
    END_DATE,
    EXTERNAL_DATA_DIR,
    GROUND_TRUTH_PATH,
    START_DATE,
    SYNTHETIC_DATA_DIR,
    TOP_BR_CITIES,
)

CATEGORIES = [
    ("cama_mesa_banho", "bed_bath_table", 110.0, 950.0, 0.19),
    ("beleza_saude", "health_beauty", 125.0, 450.0, 0.18),
    ("esporte_lazer", "sports_leisure", 145.0, 1200.0, 0.16),
    ("informatica_acessorios", "computers_accessories", 220.0, 1400.0, 0.15),
    ("moveis_decoracao", "furniture_decor", 195.0, 3200.0, 0.14),
    ("eletronicos", "electronics", 265.0, 900.0, 0.10),
    ("relogios_presentes", "watches_gifts", 160.0, 350.0, 0.08),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def generate_synthetic_olist(
    n_orders: int = 12000,
    seed: int = 42,
    output_dir: Path = SYNTHETIC_DATA_DIR,
    skip_api: bool = False,
) -> Dict[str, float]:
    """Generate realistic Olist-schema CSVs aligned to external weather & holiday data."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fetch_all_external(skip_api=skip_api)

    weather_df = pd.read_parquet(EXTERNAL_DATA_DIR / "weather_daily.parquet")
    holidays_df = pd.read_parquet(EXTERNAL_DATA_DIR / "holidays_br.parquet")
    weather_df["weather_date"] = pd.to_datetime(weather_df["weather_date"]).dt.date
    holidays_df["calendar_date"] = pd.to_datetime(holidays_df["calendar_date"]).dt.date

    rng = np.random.default_rng(seed)

    # 1. Sample order purchase dates with realistic growth trend, Black Friday spike, & strike dip
    cal = holidays_df.copy()
    cal["idx"] = np.arange(len(cal))
    growth = np.linspace(0.55, 1.55, len(cal))
    dow_mult = np.where(pd.to_datetime(cal["calendar_date"]).dt.dayofweek < 5, 1.12, 0.78)
    bf_mult = np.where(cal["is_black_friday_window"] == 1, 2.55, 1.0)
    strike_mult = np.where(cal["is_strike_window"] == 1, 0.85, 1.0)
    date_weights = growth * dow_mult * bf_mult * strike_mult
    date_weights = date_weights / date_weights.sum()

    chosen_date_idx = rng.choice(len(cal), size=n_orders, p=date_weights)
    order_dates = cal["calendar_date"].to_numpy()[chosen_date_idx]
    is_holiday = cal["is_national_holiday"].to_numpy()[chosen_date_idx]
    is_bf = cal["is_black_friday_window"].to_numpy()[chosen_date_idx]
    is_strike = cal["is_strike_window"].to_numpy()[chosen_date_idx]

    # 2. Sample customer cities from Top 10 Brazilian cities
    city_weights = np.array([c["weight"] for c in TOP_BR_CITIES], dtype=float)
    city_weights /= city_weights.sum()
    city_idx = rng.choice(len(TOP_BR_CITIES), size=n_orders, p=city_weights)
    cities = np.array([TOP_BR_CITIES[i]["city"] for i in city_idx])
    states = np.array([TOP_BR_CITIES[i]["state"] for i in city_idx])
    regions = np.array([TOP_BR_CITIES[i]["macro_region"] for i in city_idx])
    zip_prefixes = np.array([10000 + i * 7500 for i in city_idx])

    # Lookup daily weather per (order_date, city)
    w_lookup = weather_df.set_index(["weather_date", "city"])[["precipitation_mm", "temp_max_c"]]
    keys = list(zip(order_dates, cities))
    w_matched = w_lookup.reindex(keys).reset_index(drop=True)
    precip_mm = w_matched["precipitation_mm"].fillna(2.0).to_numpy(dtype=float)
    is_rain_shock = (precip_mm >= 15.0).astype(int)

    # 3. Sample product categories, prices, freight, weight
    cat_probs = np.array([c[4] for c in CATEGORIES], dtype=float)
    cat_probs /= cat_probs.sum()
    cat_idx = rng.choice(len(CATEGORIES), size=n_orders, p=cat_probs)
    cat_pt = np.array([CATEGORIES[i][0] for i in cat_idx])
    cat_en = np.array([CATEGORIES[i][1] for i in cat_idx])
    base_price = np.array([CATEGORIES[i][2] for i in cat_idx])
    base_weight = np.array([CATEGORIES[i][3] for i in cat_idx])

    price = np.round(np.clip(base_price * rng.lognormal(mean=-0.1, sigma=0.58, size=n_orders), 18.0, 1800.0), 2)
    weight_g = np.round(np.clip(base_weight * rng.lognormal(mean=0.0, sigma=0.4, size=n_orders), 100.0, 25000.0), 1)
    region_freight_mult = np.where(np.isin(regions, ["North", "Northeast"]), 1.55, 1.0)
    freight = np.round(np.clip((12.0 + 0.005 * weight_g + 0.04 * price) * region_freight_mult * rng.uniform(0.8, 1.25, n_orders), 8.0, 160.0), 2)
    order_value = price + freight
    is_high_value = (order_value > 150.0).astype(int)
    is_elec = np.isin(cat_en, ["electronics", "computers_accessories"]).astype(int)
    is_se_south = np.isin(regions, ["Southeast", "South"]).astype(int)
    is_north_ne = np.isin(regions, ["North", "Northeast"]).astype(int)

    # 4. Delivery ETA & Structural Treatment Model (strongly confounded by rain, holidays, & strike!)
    promised_days = np.round(
        np.clip(11.0 + 6.0 * is_north_ne + 2.5 * (weight_g > 2000) + rng.normal(0, 2.2, n_orders), 5, 32)
    ).astype(int)

    # Strike hits Southeast & South highway corridors disproportionately (clean DiD natural experiment!)
    in_strike_window = is_strike.astype(float)
    eta_error_cont = (
        -3.6
        + 4.4 * is_rain_shock
        + 0.055 * np.minimum(precip_mm, 60.0)
        + 3.5 * is_holiday
        + 4.8 * is_bf
        + (7.8 * is_se_south + 2.2 * (1 - is_se_south)) * in_strike_window
        + 1.1 * is_north_ne
        + 0.8 * is_high_value
        + rng.normal(0.0, 3.8, n_orders)
    )
    eta_error_days = np.round(eta_error_cont).astype(int)
    actual_days = np.maximum(2, promised_days + eta_error_days)
    # Recompute exact integer eta_error_days after clipping actual_days
    eta_error_days = actual_days - promised_days
    is_late = (eta_error_days > 0).astype(int)

    # 5. Known Ground-Truth Heterogeneous Causal Effect tau*(X) on P(1-star review)
    #    - Base causal effect of late delivery: +0.16
    #    - High-value (>R$150) orders suffer an extra +0.18
    #    - Electronics / computers suffer an extra +0.08
    #    - Southeast customers have slightly tighter SLA expectations (+0.04)
    #    - Sharp discontinuity right at eta_error_days = 0 for clean RDD identification!
    true_tau_i = (
        0.16
        + 0.18 * is_high_value
        + 0.08 * is_elec
        + 0.04 * (regions == "Southeast").astype(float)
    )

    # Direct confounding effects of external context on baseline 1-star risk (even when on-time!)
    base_prob_1star = np.clip(
        0.065
        + 0.125 * is_rain_shock
        + 0.0018 * np.minimum(precip_mm, 60.0)
        + 0.095 * is_holiday
        + 0.115 * is_bf
        + 0.145 * in_strike_window
        + 0.025 * is_north_ne
        + 0.015 * is_high_value
        + 0.004 * np.clip(eta_error_days, -10, 15),  # gentle running-variable slope for RDD
        0.02,
        0.55,
    )
    prob_1star = np.clip(base_prob_1star + true_tau_i * is_late, 0.01, 0.96)
    is_1_star = (rng.random(n_orders) < prob_1star).astype(int)

    # Map to realistic 1-5 review_score distribution
    non_1_scores = rng.choice([2, 3, 4, 5], size=n_orders, p=[0.06, 0.12, 0.28, 0.54])
    review_score = np.where(is_1_star == 1, 1, non_1_scores)

    # 6. Build all 9 Olist-schema CSV tables
    order_ids = [f"ord_{i:06d}" for i in range(n_orders)]
    customer_ids = [f"cust_{i:06d}" for i in range(n_orders)]
    customer_unique_ids = [f"cuniq_{rng.integers(0, int(n_orders * 0.92)):06d}" for _ in range(n_orders)]
    product_ids = [f"prod_{cat_idx[i]}_{rng.integers(0, 60):03d}" for i in range(n_orders)]
    seller_ids = [f"sell_{rng.integers(0, 120):04d}" for _ in range(n_orders)]

    purchase_ts = pd.to_datetime(order_dates) + pd.to_timedelta(rng.integers(8, 22, n_orders), unit="h")
    approved_ts = purchase_ts + pd.to_timedelta(rng.integers(1, 12, n_orders), unit="h")
    carrier_ts = purchase_ts + pd.to_timedelta(np.maximum(1, actual_days // 3), unit="D")
    delivered_ts = purchase_ts + pd.to_timedelta(actual_days, unit="D")
    estimated_ts = purchase_ts + pd.to_timedelta(promised_days, unit="D")
    review_ts = delivered_ts + pd.to_timedelta(rng.integers(1, 5, n_orders), unit="D")

    orders_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": customer_ids,
            "order_status": "delivered",
            "order_purchase_timestamp": purchase_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "order_approved_at": approved_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "order_delivered_carrier_date": carrier_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "order_delivered_customer_date": delivered_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "order_estimated_delivery_date": estimated_ts.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )

    items_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "order_item_id": 1,
            "product_id": product_ids,
            "seller_id": seller_ids,
            "shipping_limit_date": carrier_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "price": price,
            "freight_value": freight,
        }
    )

    reviews_df = pd.DataFrame(
        {
            "review_id": [f"rev_{i:06d}" for i in range(n_orders)],
            "order_id": order_ids,
            "review_score": review_score,
            "review_comment_title": "",
            "review_comment_message": "",
            "review_creation_date": review_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "review_answer_timestamp": (review_ts + pd.to_timedelta(1, unit="D")).strftime("%Y-%m-%d %H:%M:%S"),
        }
    )

    customers_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "customer_unique_id": customer_unique_ids,
            "customer_zip_code_prefix": zip_prefixes,
            "customer_city": cities,
            "customer_state": states,
        }
    )

    # Deduplicated products table
    prod_df = (
        pd.DataFrame(
            {
                "product_id": product_ids,
                "product_category_name": cat_pt,
                "product_name_lenght": 45,
                "product_description_lenght": 600,
                "product_photos_qty": 2,
                "product_weight_g": weight_g,
                "product_length_cm": 28,
                "product_height_cm": 16,
                "product_width_cm": 22,
            }
        )
        .drop_duplicates(subset=["product_id"])
        .reset_index(drop=True)
    )

    seller_city_idx = rng.choice(len(TOP_BR_CITIES), size=120)
    sellers_df = pd.DataFrame(
        {
            "seller_id": [f"sell_{i:04d}" for i in range(120)],
            "seller_zip_code_prefix": [10000 + int(j) * 7500 for j in seller_city_idx],
            "seller_city": [TOP_BR_CITIES[int(j)]["city"] for j in seller_city_idx],
            "seller_state": [TOP_BR_CITIES[int(j)]["state"] for j in seller_city_idx],
        }
    )

    pay_types = rng.choice(["credit_card", "boleto", "voucher", "debit_card"], size=n_orders, p=[0.74, 0.19, 0.05, 0.02])
    installments = np.where(pay_types == "credit_card", rng.choice([1, 2, 3, 6, 10], size=n_orders, p=[0.35, 0.2, 0.2, 0.15, 0.1]), 1)
    payments_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "payment_sequential": 1,
            "payment_type": pay_types,
            "payment_installments": installments,
            "payment_value": np.round(order_value, 2),
        }
    )

    geo_df = pd.DataFrame(
        [
            {
                "geolocation_zip_code_prefix": 10000 + i * 7500,
                "geolocation_lat": c["lat"],
                "geolocation_lng": c["lon"],
                "geolocation_city": c["city"],
                "geolocation_state": c["state"],
            }
            for i, c in enumerate(TOP_BR_CITIES)
        ]
    )

    translation_df = pd.DataFrame(
        [{"product_category_name": c[0], "product_category_name_english": c[1]} for c in CATEGORIES]
    )

    # Save all 9 canonical Olist CSVs
    orders_df.to_csv(output_dir / "olist_orders_dataset.csv", index=False)
    items_df.to_csv(output_dir / "olist_order_items_dataset.csv", index=False)
    reviews_df.to_csv(output_dir / "olist_order_reviews_dataset.csv", index=False)
    customers_df.to_csv(output_dir / "olist_customers_dataset.csv", index=False)
    prod_df.to_csv(output_dir / "olist_products_dataset.csv", index=False)
    sellers_df.to_csv(output_dir / "olist_sellers_dataset.csv", index=False)
    payments_df.to_csv(output_dir / "olist_order_payments_dataset.csv", index=False)
    geo_df.to_csv(output_dir / "olist_geolocation_dataset.csv", index=False)
    translation_df.to_csv(output_dir / "product_category_name_translation.csv", index=False)

    # Compute & persist exact ground-truth ATE and segment CATEs for M3/M5 validation
    naive_diff = float(is_1_star[is_late == 1].mean() - is_1_star[is_late == 0].mean())
    ground_truth = {
        "n_orders": int(n_orders),
        "seed": int(seed),
        "true_ate": round(float(true_tau_i.mean()), 4),
        "true_cate_high_value": round(float(true_tau_i[is_high_value == 1].mean()), 4),
        "true_cate_standard": round(float(true_tau_i[is_high_value == 0].mean()), 4),
        "true_cate_electronics": round(float(true_tau_i[is_elec == 1].mean()), 4),
        "observed_naive_diff": round(naive_diff, 4),
        "late_delivery_rate": round(float(is_late.mean()), 4),
        "one_star_rate": round(float(is_1_star.mean()), 4),
        "confounders": ["daily_precip_mm", "is_rain_shock", "is_national_holiday", "is_black_friday_window", "is_strike_window"],
    }
    GROUND_TRUTH_PATH.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return ground_truth


if __name__ == "__main__":
    gt = generate_synthetic_olist()
    print("Synthetic Olist dataset generated:", json.dumps(gt, indent=2))
