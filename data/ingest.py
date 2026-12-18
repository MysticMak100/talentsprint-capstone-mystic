"""DuckDB ELT pipeline: loads real Kaggle Olist CSVs (or uploaded / synthetic fallback) + external Parquets.

Owner: Track 1 (Data Engineering, External APIs & KPI Decomposition)

Zero-config & live-upload behavior:
  - If all 9 Kaggle Olist CSVs exist in the selected `raw_dir` (default `data/raw/` or `data/uploaded/`)
    and `force_synthetic=False`, loads real Olist commercial data seamlessly.
  - Otherwise, invokes `data/generate_sample.py` to create realistic Olist-schema CSVs with
    known rain/holiday/strike confounding under `data/synthetic/`.
  - Pre-aggregates the 1M-row geolocation CSV to median lat/lon per zip_code_prefix during load
    to keep DuckDB compact and memory-safe on free cloud hosting.
  - Loads cached external Parquet tables (Open-Meteo 27-state weather + 3-day rolling rain,
    Nager.Date holidays, FRED macro) and executes every SQL mart script in `sql/`.
  - Persists a data-quality & provenance audit into `outputs/details/ingestion_metadata.json`.
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import duckdb
import requests

from data.fetch_external import fetch_all_external
from data.generate_sample import generate_synthetic_olist
from src.common.config import (
    DEFAULT_DB_PATH,
    DEFAULT_OLIST_DATA_URL,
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
    "raw_category_translation": "product_category_name_translation.csv",
}

REQUIRED_FILE_SET = set(OLIST_REQUIRED_FILES)


def inspect_olist_dir(raw_dir: Path = RAW_DATA_DIR) -> Tuple[List[str], List[str]]:
    """Return (present_files, missing_files) among the 9 canonical Olist CSV filenames."""
    present = [f for f in OLIST_REQUIRED_FILES if (raw_dir / f).exists() and (raw_dir / f).stat().st_size > 0]
    missing = [f for f in OLIST_REQUIRED_FILES if f not in present]
    return present, missing


def has_real_olist_csvs(raw_dir: Path = RAW_DATA_DIR) -> bool:
    """Return True if all 9 canonical Kaggle Olist CSV files are present in `raw_dir`."""
    _, missing = inspect_olist_dir(raw_dir)
    return len(missing) == 0


def normalize_download_url(url: str) -> str:
    """Convert standard Google Drive share links into direct download URLs; pass other URLs through."""
    cleaned = url.strip()
    m = re.search(r"drive\.google\.com/file/d/([A-Za-z0-9_-]+)", cleaned)
    if m:
        return f"https://drive.usercontent.google.com/download?id={m.group(1)}&export=download&confirm=t"
    m2 = re.search(r"drive\.google\.com/open\?id=([A-Za-z0-9_-]+)", cleaned)
    if m2:
        return f"https://drive.usercontent.google.com/download?id={m2.group(1)}&export=download&confirm=t"
    return cleaned


def extract_olist_zip_path(zip_path: Path, target_dir: Path) -> Dict[str, object]:
    """Stream-extract only the 9 canonical Olist CSVs from a ZIP on disk (ZipSlip-safe, low RAM)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    ignored: List[str] = []
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(
            "Downloaded file is not a valid ZIP archive. If using Google Drive, ensure the file is "
            "shared publicly as 'Anyone with the link (Viewer)'."
        )
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_base = Path(member.filename).name
            if member_base in REQUIRED_FILE_SET:
                dest = (target_dir / member_base).resolve()
                if dest.parent != target_dir.resolve():
                    continue
                with zf.open(member, "r") as src, open(dest, "wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
                if member_base not in saved:
                    saved.append(member_base)
            elif not member.filename.startswith("__MACOSX"):
                ignored.append(member_base)
    present, missing = inspect_olist_dir(target_dir)
    return {
        "saved": sorted(saved),
        "ignored": sorted(set(ignored)),
        "present": present,
        "missing": missing,
        "is_complete": len(missing) == 0,
    }


def download_olist_zip_from_url(
    url: str | None = None,
    target_dir: Path = RAW_DATA_DIR,
    timeout: int = 120,
) -> Dict[str, object]:
    """Stream-download the preloaded Kaggle Olist ZIP from a public URL and extract into `target_dir`."""
    raw_url = (url or os.getenv("OLIST_DATA_URL") or DEFAULT_OLIST_DATA_URL).strip()
    dl_url = normalize_download_url(raw_url)
    target_dir.mkdir(parents=True, exist_ok=True)

    tmp_fd, tmp_name = tempfile.mkstemp(prefix="olist_dl_", suffix=".zip", dir=str(target_dir.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        try:
            with requests.get(dl_url, stream=True, timeout=timeout, allow_redirects=True) as resp:
                resp.raise_for_status()
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    raise RuntimeError(
                        "The dataset URL returned an HTML webpage instead of a ZIP file. "
                        "Check that the release/file is publicly accessible (Viewer)."
                    )
                with open(tmp_path, "wb") as dst:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            dst.write(chunk)
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not download preloaded Olist ZIP from {dl_url}: {exc}") from exc

        report = extract_olist_zip_path(tmp_path, target_dir)
        if not report["is_complete"]:
            raise RuntimeError(
                f"Downloaded ZIP was missing {len(report['missing'])} required Olist CSV(s): "
                f"{', '.join(report['missing'])}"
            )
        return report
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def extract_uploaded_olist_files(
    uploaded_items: Iterable[Tuple[str, bytes]],
    target_dir: Path,
) -> Dict[str, object]:
    """Safely save uploaded Olist CSVs or extract them from a Kaggle ZIP archive into `target_dir`.

    Prevents ZipSlip path traversal by flattening to verified basenames matching `OLIST_REQUIRED_FILES`.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    ignored: List[str] = []

    for orig_name, raw_bytes in uploaded_items:
        base = Path(orig_name).name
        if base.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    member_base = Path(member.filename).name
                    if member_base in REQUIRED_FILE_SET:
                        dest = (target_dir / member_base).resolve()
                        if dest.parent != target_dir.resolve():
                            continue
                        with zf.open(member, "r") as src, open(dest, "wb") as dst:
                            while True:
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)
                        if member_base not in saved:
                            saved.append(member_base)
                    elif not member.filename.startswith("__MACOSX"):
                        ignored.append(member_base)
        elif base in REQUIRED_FILE_SET:
            dest = (target_dir / base).resolve()
            dest.write_bytes(raw_bytes)
            if base not in saved:
                saved.append(base)
        else:
            ignored.append(base)

    present, missing = inspect_olist_dir(target_dir)
    return {
        "saved": sorted(saved),
        "ignored": sorted(set(ignored)),
        "present": present,
        "missing": missing,
        "is_complete": len(missing) == 0,
    }


def build_duckdb(
    db_path: Path = DEFAULT_DB_PATH,
    force_synthetic: bool = False,
    skip_api: bool = False,
    n_synthetic_orders: int = 12000,
    raw_dir: Path | None = None,
) -> Dict[str, object]:
    """Ingest anchor + external datasets into DuckDB and materialize SQL mart views."""
    ext_sources = fetch_all_external(skip_api=skip_api)
    candidate_raw = raw_dir if raw_dir is not None else RAW_DATA_DIR

    if not force_synthetic and has_real_olist_csvs(candidate_raw):
        source_dir = candidate_raw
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
        # Load 8 Olist anchor CSVs directly via DuckDB streaming reader
        for table_name, csv_name in RAW_TABLE_MAP.items():
            csv_path = (source_dir / csv_name).as_posix()
            con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS "
                f"SELECT * FROM read_csv_auto('{csv_path}', ignore_errors=true);"
            )

        # Collapse ~1M-row geolocation CSV to median lat/lon per zip prefix (Track 1 efficiency upgrade)
        geo_path = (source_dir / "olist_geolocation_dataset.csv").as_posix()
        con.execute(
            f"""
            CREATE OR REPLACE TABLE raw_geolocation AS
            SELECT
                TRY_CAST(geolocation_zip_code_prefix AS BIGINT) AS geolocation_zip_code_prefix,
                MEDIAN(TRY_CAST(geolocation_lat AS DOUBLE)) AS geolocation_lat,
                MEDIAN(TRY_CAST(geolocation_lng AS DOUBLE)) AS geolocation_lng,
                FIRST(geolocation_city) AS geolocation_city,
                FIRST(geolocation_state) AS geolocation_state
            FROM read_csv_auto('{geo_path}', ignore_errors=true)
            WHERE TRY_CAST(geolocation_zip_code_prefix AS BIGINT) IS NOT NULL
            GROUP BY 1;
            """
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

        # Lightweight Data Quality Audit (Track 1)
        n_raw_orders = int(con.execute("SELECT COUNT(*) FROM raw_orders").fetchone()[0])
        n_raw_reviews = int(con.execute("SELECT COUNT(*) FROM raw_order_reviews").fetchone()[0])
        n_unique_rev_orders = int(con.execute("SELECT COUNT(DISTINCT order_id) FROM raw_order_reviews").fetchone()[0])
        n_weather_states = int(con.execute("SELECT COUNT(DISTINCT state) FROM ext_weather_daily").fetchone()[0])
        n_zip_prefixes = int(con.execute("SELECT COUNT(*) FROM raw_geolocation").fetchone()[0])
        d_min, d_max = con.execute("SELECT MIN(order_date), MAX(order_date) FROM mart_orders_enriched").fetchone()
        data_quality = {
            "raw_orders_rows": n_raw_orders,
            "delivered_reviewed_orders": counts["mart_orders_enriched"],
            "duplicate_reviews_deduped": max(n_raw_reviews - n_unique_rev_orders, 0),
            "unique_zip_prefixes": n_zip_prefixes,
            "weather_states_covered": n_weather_states,
            "date_min": str(d_min) if d_min is not None else "",
            "date_max": str(d_max) if d_max is not None else "",
        }
    finally:
        con.close()

    metadata: Dict[str, object] = {
        "anchor_mode": anchor_mode,
        "source_dir": str(source_dir),
        "db_path": str(db_path),
        "external_sources": ext_sources,
        "mart_row_counts": counts,
        "data_quality": data_quality,
    }
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    (DETAILS_DIR / "ingestion_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = build_duckdb()
    print("DuckDB build complete:", json.dumps(meta, indent=2))
