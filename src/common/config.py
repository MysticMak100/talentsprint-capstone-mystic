"""Shared project paths, geography mappings, and experiment constants."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
UPLOADED_DATA_DIR = DATA_DIR / "uploaded"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
EXTERNAL_CACHE_DIR = DATA_DIR / "external_cache"
SQL_DIR = ROOT_DIR / "sql"
OUTPUTS_DIR = ROOT_DIR / "outputs"
DETAILS_DIR = OUTPUTS_DIR / "details"
DEFAULT_DB_PATH = DATA_DIR / "causalpulse.duckdb"
FINDINGS_PATH = OUTPUTS_DIR / "findings.json"
BRIEF_PATH = OUTPUTS_DIR / "executive_brief.md"
BRIEF_SIMPLE_PATH = OUTPUTS_DIR / "executive_brief_simple.md"
GROUND_TRUTH_PATH = SYNTHETIC_DATA_DIR / "synthetic_ground_truth.json"
DAG_IMAGE_PATH = ROOT_DIR / "docs" / "assets" / "causal_dag_track4.png"

# Read-only preloaded Kaggle Olist ZIP asset (not committed to Git; CC BY-NC-SA 4.0, Olist 2018)
# Override via `OLIST_DATA_URL` env var or Streamlit/HF Secrets if hosting your own mirror.
DEFAULT_OLIST_DATA_URL = (
    "https://github.com/MysticMak100/talentsprint-capstone-mystic/releases/download/"
    "data-v1/olist_brazilian_ecommerce.zip"
)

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

# Top 10 Brazilian cities in Olist (used for synthetic sample weighting)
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

# All 27 Brazilian state capitals (Track 1 upgrade so every Olist state joins local weather)
BR_STATE_CAPITALS = [
    {"city": "rio branco", "state": "AC", "lat": -9.9754, "lon": -67.8249},
    {"city": "maceio", "state": "AL", "lat": -9.6658, "lon": -35.7353},
    {"city": "manaus", "state": "AM", "lat": -3.1190, "lon": -60.0217},
    {"city": "macapa", "state": "AP", "lat": 0.0349, "lon": -51.0694},
    {"city": "salvador", "state": "BA", "lat": -12.9714, "lon": -38.5014},
    {"city": "fortaleza", "state": "CE", "lat": -3.7319, "lon": -38.5267},
    {"city": "brasilia", "state": "DF", "lat": -15.7975, "lon": -47.8919},
    {"city": "vitoria", "state": "ES", "lat": -20.3155, "lon": -40.3128},
    {"city": "goiania", "state": "GO", "lat": -16.6869, "lon": -49.2648},
    {"city": "sao luis", "state": "MA", "lat": -2.5307, "lon": -44.3068},
    {"city": "belo horizonte", "state": "MG", "lat": -19.9167, "lon": -43.9345},
    {"city": "campo grande", "state": "MS", "lat": -20.4697, "lon": -54.6201},
    {"city": "cuiaba", "state": "MT", "lat": -15.6014, "lon": -56.0979},
    {"city": "belem", "state": "PA", "lat": -1.4558, "lon": -48.4902},
    {"city": "joao pessoa", "state": "PB", "lat": -7.1195, "lon": -34.8450},
    {"city": "recife", "state": "PE", "lat": -8.0476, "lon": -34.8770},
    {"city": "teresina", "state": "PI", "lat": -5.0892, "lon": -42.8019},
    {"city": "curitiba", "state": "PR", "lat": -25.4284, "lon": -49.2733},
    {"city": "rio de janeiro", "state": "RJ", "lat": -22.9068, "lon": -43.1729},
    {"city": "natal", "state": "RN", "lat": -5.7945, "lon": -35.2110},
    {"city": "porto velho", "state": "RO", "lat": -8.7612, "lon": -63.9004},
    {"city": "boa vista", "state": "RR", "lat": 2.8235, "lon": -60.6758},
    {"city": "porto alegre", "state": "RS", "lat": -30.0346, "lon": -51.2177},
    {"city": "florianopolis", "state": "SC", "lat": -27.5954, "lon": -48.5480},
    {"city": "aracaju", "state": "SE", "lat": -10.9472, "lon": -37.0731},
    {"city": "sao paulo", "state": "SP", "lat": -23.5505, "lon": -46.6333},
    {"city": "palmas", "state": "TO", "lat": -10.1689, "lon": -48.3317},
]

# Unified 28 weather locations (all 27 state capitals + Campinas for high-volume SP coverage)
WEATHER_LOCATIONS = [
    {**c, "macro_region": BR_STATE_TO_REGION[c["state"]]} for c in BR_STATE_CAPITALS
] + [{"city": "campinas", "state": "SP", "macro_region": "Southeast", "lat": -22.9099, "lon": -47.0626}]

# Analysis date horizon (Olist commercial window)
START_DATE = "2016-09-01"
END_DATE = "2018-09-30"
MIN_DAILY_ORDERS_FOR_TS = 15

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
