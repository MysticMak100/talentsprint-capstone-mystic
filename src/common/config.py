"""Shared project paths, geography mappings, and experiment constants."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
EXTERNAL_CACHE_DIR = DATA_DIR / "external_cache"
SQL_DIR = ROOT_DIR / "sql"
OUTPUTS_DIR = ROOT_DIR / "outputs"
DETAILS_DIR = OUTPUTS_DIR / "details"
DEFAULT_DB_PATH = DATA_DIR / "causalpulse.duckdb"
FINDINGS_PATH = OUTPUTS_DIR / "findings.json"
BRIEF_PATH = OUTPUTS_DIR / "executive_brief.md"
GROUND_TRUTH_PATH = SYNTHETIC_DATA_DIR / "synthetic_ground_truth.json"

# Canonical 9 Olist Kaggle filenames (drop real Kaggle CSVs into data/raw/)
OLIST_REQUIRED_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
]

# Top 10 Brazilian cities in Olist (lat/lon for Open-Meteo Historical Weather API)
TOP_BR_CITIES = [
    {"city": "sao paulo", "state": "SP", "macro_region": "Southeast", "lat": -23.5505, "lon": -46.6333, "weight": 0.28},
    {"city": "rio de janeiro", "state": "RJ", "macro_region": "Southeast", "lat": -22.9068, "lon": -43.1729, "weight": 0.14},
    {"city": "belo horizonte", "state": "MG", "macro_region": "Southeast", "lat": -19.9167, "lon": -43.9345, "weight": 0.09},
    {"city": "brasilia", "state": "DF", "macro_region": "Center-West", "lat": -15.7975, "lon": -47.8919, "weight": 0.07},
    {"city": "curitiba", "state": "PR", "macro_region": "South", "lat": -25.4284, "lon": -49.2733, "weight": 0.08},
    {"city": "porto alegre", "state": "RS", "macro_region": "South", "lat": -30.0346, "lon": -51.2177, "weight": 0.07},
    {"city": "salvador", "state": "BA", "macro_region": "Northeast", "lat": -12.9714, "lon": -38.5014, "weight": 0.08},
    {"city": "fortaleza", "state": "CE", "macro_region": "Northeast", "lat": -3.7319, "lon": -38.5267, "weight": 0.07},
    {"city": "campinas", "state": "SP", "macro_region": "Southeast", "lat": -22.9099, "lon": -47.0626, "weight": 0.06},
    {"city": "manaus", "state": "AM", "macro_region": "North", "lat": -3.1190, "lon": -60.0217, "weight": 0.06},
]

# Official IBGE state -> macro-region mapping (used in SQL marts & slice grids)
BR_STATE_TO_REGION = {
    "SP": "Southeast", "RJ": "Southeast", "MG": "Southeast", "ES": "Southeast",
    "PR": "South", "RS": "South", "SC": "South",
    "BA": "Northeast", "CE": "Northeast", "PE": "Northeast", "MA": "Northeast",
    "PB": "Northeast", "RN": "Northeast", "AL": "Northeast", "PI": "Northeast", "SE": "Northeast",
    "DF": "Center-West", "GO": "Center-West", "MT": "Center-West", "MS": "Center-West",
    "AM": "North", "PA": "North", "RO": "North", "TO": "North", "AC": "North", "AP": "North", "RR": "North",
}

# Analysis date horizon (Olist commercial window)
START_DATE = "2016-10-01"
END_DATE = "2018-08-31"

# Major historical Brazil retail & logistics event windows in Olist
STRIKE_START = "2018-05-21"
STRIKE_END = "2018-05-31"
BLACK_FRIDAY_DATES = {"2016-11-25", "2017-11-24"}

# FRED Brazil macroeconomic series (direct keyless CSV download)
FRED_SERIES = {
    "DEXBZUS": "usd_brl_rate",
    "BRACPIALLMINMEI": "br_cpi_index",
    "CSCICP02BRM460S": "br_consumer_confidence",
}
