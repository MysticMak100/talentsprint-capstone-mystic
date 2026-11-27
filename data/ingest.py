"""DuckDB ELT pipeline: loads real Kaggle Olist CSVs (or synthetic fallback) + external Parquets.

Owner: Track 1 (Data Engineering, External APIs & KPI Decomposition)

Zero-config behavior:
  - If all 9 Kaggle Olist CSVs exist in `data/raw/` (and `force_synthetic=False`), loads real
    Olist commercial data seamlessly.
  - Otherwise, invokes `data/generate_sample.py` to create realistic Olist-schema CSVs with
    known rain/holiday/strike confounding under `data/synthetic/`.
  - Loads cached external Parquet tables (Open-Meteo weather, Nager.Date holidays, FRED macro)
    and executes every SQL mart script in `sql/` to build `data/causalpulse.duckdb`.

TODO(full-solution — Track 1):
  - Add schema assertions & data-quality checks (missing rate, duplicate order_ids, date gaps).
  - Support incremental Parquet partitioning for multi-year datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import duckdb

from data.fetch_external import fetch_all_external
from data.generate_sample import generate_synthetic_olist
from src.common.config import (
    DEFAULT_DB_PATH,
    DETAILS_DIR,
    EXTERNAL_DATA_DIR,
    OLIST_REQUIRED_FILES,
    RAW_DATA_DIR,
    SQL_DIR,
    SYNTHETIC_DATA_DIR,
)

RAW_TABLE_MAP = {
    "raw_orders": "olist_orders_dataset.csv",
    "raw_order_items": "olist_order_items_dataset.csv",
    "raw_order_reviews": "olist_order_reviews_dataset.csv",
    "raw_customers": "olist_customers_dataset.csv",
    "raw_products": "olist_products_dataset.csv",
    "raw_sellers": "olist_sellers_dataset.csv",
    "raw_order_payments": "olist_order_payments_dataset.csv",
    "raw_geolocation": "olist_geolocation_dataset.csv",
    "raw_category_translation": "product_category_name_translation.csv",
}


def has_real_olist_csvs(raw_dir: Path = RAW_DATA_DIR) -> bool:
    """Return True if all 9 canonical Kaggle Olist CSV files are present in `data/raw/`."""
    return all((raw_dir / fname).exists() for fname in OLIST_REQUIRED_FILES)


def build_duckdb(
    db_path: Path = DEFAULT_DB_PATH,
    force_synthetic: bool = False,
    skip_api: bool = False,
    n_synthetic_orders: int = 12000,
) -> Dict[str, object]:
    """Ingest anchor + external datasets into DuckDB and materialize SQL mart views."""
    ext_sources = fetch_all_external(skip_api=skip_api)

    if not force_synthetic and has_real_olist_csvs():
        source_dir = RAW_DATA_DIR
        anchor_mode = "real_kaggle_olist"
    else:
        source_dir = SYNTHETIC_DATA_DIR
        anchor_mode = "synthetic_olist"
        generate_synthetic_olist(
            n_orders=n_synthetic_orders,
            output_dir=SYNTHETIC_DATA_DIR,
            skip_api=True,  # already fetched above
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        # Load 9 Olist anchor CSVs
        for table_name, csv_name in RAW_TABLE_MAP.items():
            csv_path = (source_dir / csv_name).as_posix()
            con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS "
                f"SELECT * FROM read_csv_auto('{csv_path}', ignore_errors=true);"
            )

        # Load cached external Parquet tables
        ext_tables = {
            "ext_weather_daily": EXTERNAL_DATA_DIR / "weather_daily.parquet",
            "ext_holidays_br": EXTERNAL_DATA_DIR / "holidays_br.parquet",
            "ext_macro_br": EXTERNAL_DATA_DIR / "macro_br.parquet",
        }
        for table_name, pq_path in ext_tables.items():
            con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS "
                f"SELECT * FROM read_parquet('{pq_path.as_posix()}');"
            )

        # Execute SQL mart view definitions in order
        for sql_file in sorted(SQL_DIR.glob("*.sql")):
            sql_text = sql_file.read_text(encoding="utf-8")
            con.execute(sql_text)

        counts = {
            view: int(con.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0])
            for view in (
                "mart_orders_enriched",
                "mart_daily_kpis",
                "mart_causal_panel",
                "mart_uplift_features",
            )
        }
    finally:
        con.close()

    metadata = {
        "anchor_mode": anchor_mode,
        "db_path": str(db_path),
        "external_sources": ext_sources,
        "mart_row_counts": counts,
    }
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    (DETAILS_DIR / "ingestion_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = build_duckdb()
    print("DuckDB build complete:", json.dumps(meta, indent=2))
