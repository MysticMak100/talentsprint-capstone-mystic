"""CausalPulse End-to-End PoC Pipeline Orchestrator.

Runs all 6 decoupled pillars in one reproducible command:
  1. External Context Fetch (Open-Meteo, Nager.Date, FRED -> Parquet with offline fallback)
  2. Anchor Olist Ingestion (Real Kaggle CSVs in `data/raw/` OR synthetic zero-config fallback)
  3. DuckDB SQL Mart Materialization (`data/causalpulse.duckdb` via `sql/*.sql`)
  4. M1-M5 Analytical Engines -> schema-validated `outputs/findings.json`
  5. M6 Citation-Grounded Executive Brief -> `outputs/executive_brief.md`

Usage:
    python run_poc.py                  # Full run (auto-uses real Olist CSVs if present, else synthetic)
    python run_poc.py --synthetic      # Force zero-config synthetic Olist dataset
    python run_poc.py --skip-api       # Use offline cached external Parquets without network calls
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

# Ensure repository root is importable when invoked from any working directory
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.ingest import build_duckdb
from src.causal_inference.causal_engine import run_m4
from src.causal_ml.uplift_engine import run_m5
from src.common.config import BRIEF_PATH, DEFAULT_DB_PATH, FINDINGS_PATH
from src.common.schema import FindingRecord, save_findings
from src.copilot.brief_generator import generate_executive_brief
from src.diagnostics.kpi_decomposition import run_m1
from src.diagnostics.timeseries_forecast import run_m2
from src.stats_guardrails.guardrails import run_m3


def run_pipeline(
    db_path: Path = DEFAULT_DB_PATH,
    force_synthetic: bool = False,
    skip_api: bool = False,
    n_synthetic_orders: int = 12000,
    llm_provider: str | None = None,
) -> List[FindingRecord]:
    """Execute the full CausalPulse PoC pipeline end-to-end."""
    t0 = time.perf_counter()
    print("=" * 72)
    print("CausalPulse PoC — End-to-End Context-Aware Causal AI Pipeline")
    print("=" * 72)

    print("\n[0/6] Ingesting anchor dataset + external APIs into DuckDB...")
    meta = build_duckdb(
        db_path=db_path,
        force_synthetic=force_synthetic,
        skip_api=skip_api,
        n_synthetic_orders=n_synthetic_orders,
    )
    print(f"      Anchor mode: {meta['anchor_mode']}")
    print(f"      External sources: {meta['external_sources']}")
    print(f"      DuckDB marts: {meta['mart_row_counts']}")

    findings: List[FindingRecord] = []

    print("\n[1/6] Running M1: KPI Tree & Exact Kitagawa Mix-Shift Decomposition...")
    findings.extend(run_m1(db_path=db_path))

    print("[2/6] Running M2: ruptures PELT Change-Points, STL Anomalies & External Forecast...")
    findings.extend(run_m2(db_path=db_path))

    print("[3/6] Running M3: Power, BH-FDR (25+ slices), Bayesian Lift & Synthetic MAE Benchmark...")
    findings.extend(run_m3(db_path=db_path))

    print("[4/6] Running M4: Causal DAG, Naive vs. PSM/DiD, ETA=0 RDD & DoWhy Refuters...")
    findings.extend(run_m4(db_path=db_path))

    print("[5/6] Running M5: EconML CausalForestDML Segment CATE & Targeting ROI...")
    findings.extend(run_m5(db_path=db_path))

    validated = save_findings(findings, FINDINGS_PATH)
    print(f"\n[✓] Validated and wrote {len(validated)} canonical records -> {FINDINGS_PATH}")

    print("[6/6] Running M6: Citation-Grounded Executive Brief Generator...")
    _, mode_used = generate_executive_brief(
        findings_path=FINDINGS_PATH,
        output_path=BRIEF_PATH,
        provider_override=llm_provider,
    )
    print(f"[✓] Generated Executive Brief ({mode_used}) -> {BRIEF_PATH}")

    elapsed = time.perf_counter() - t0
    print("=" * 72)
    print(f"Pipeline complete in {elapsed:.1f}s! Launch UI with: streamlit run app/main.py")
    print("=" * 72)
    return validated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CausalPulse Capstone PoC pipeline end-to-end.")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic Olist generator even if real CSVs exist.")
    parser.add_argument("--skip-api", action="store_true", help="Skip live REST API calls and use offline cached Parquets.")
    parser.add_argument("--n-orders", type=int, default=12000, help="Synthetic order count (default: 12000).")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH, help="Target DuckDB path.")
    parser.add_argument("--llm-provider", type=str, default=None, help="Override LLM_PROVIDER (offline | gemini | openai).")
    args = parser.parse_args()

    run_pipeline(
        db_path=args.db_path,
        force_synthetic=args.synthetic,
        skip_api=args.skip_api,
        n_synthetic_orders=args.n_orders,
        llm_provider=args.llm_provider,
    )


if __name__ == "__main__":
    main()
