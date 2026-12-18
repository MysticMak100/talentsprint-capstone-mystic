"""CausalPulse End-to-End Pipeline Orchestrator (All 6 Integrated Tracks).

Runs all 6 decoupled pillars in one reproducible command (or via Streamlit's live runner):
  0. External Context Fetch (Open-Meteo 27-state weather + 3-day rolling rain, Nager.Date, FRED)
     + Anchor Olist Ingestion (Real Kaggle CSVs in `data/raw/` / `data/uploaded/` OR synthetic fallback)
     + DuckDB SQL Mart Materialization (`data/causalpulse.duckdb` via `sql/*.sql`)
  1. M1: KPI Tree, Operational Diagnostics & Exact Kitagawa Mix-Shift
  2. M2: ruptures PELT Change-Points, STL Anomalies & External-Signal Forecast
  3. M3: Fixed-MDE Power (multi-MDE), BH/BY FDR, Bayesian Lift & Synthetic MAE Proof
  4. M4: Domain DAG, PSM + Overlap, Strike DiD, ETA=0 RDD & DoWhy Refuters
  5. M5: EconML CausalForestDML Segment CATE, IPW Balance & 5-Policy Targeting ROI
     + Track 3 cross-module BH-FDR backfill across M4 p-values -> `outputs/findings.json`
  6. M6: Citation-Grounded Executive Brief + Grounding Audit -> `outputs/executive_brief.md`

Usage:
    python run_poc.py                  # Full run (auto-uses real Olist CSVs if present, else synthetic)
    python run_poc.py --synthetic      # Force zero-config synthetic Olist dataset
    python run_poc.py --skip-api       # Use offline cached external Parquets without network calls
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, List

# Ensure repository root is importable when invoked from any working directory
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.ingest import build_duckdb
from src.causal_inference.causal_engine import run_m4
from src.causal_ml.uplift_engine import run_m5
from src.common.config import BRIEF_PATH, BRIEF_SIMPLE_PATH, DEFAULT_DB_PATH, DETAILS_DIR, FINDINGS_PATH
from src.common.schema import FindingRecord, save_findings
from src.copilot.brief_generator import generate_executive_brief
from src.diagnostics.kpi_decomposition import run_m1
from src.diagnostics.timeseries_forecast import run_m2
from src.stats_guardrails.guardrails import backfill_fdr_on_findings, run_m3


def run_pipeline(
    db_path: Path = DEFAULT_DB_PATH,
    force_synthetic: bool = False,
    skip_api: bool = False,
    n_synthetic_orders: int = 12000,
    llm_provider: str | None = None,
    api_key_override: str | None = None,
    raw_dir: Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> List[FindingRecord]:
    """Execute the full CausalPulse pipeline end-to-end across Tracks 1-6."""
    t0 = time.perf_counter()

    def _emit(msg: str) -> None:
        print(msg, flush=True)
        if progress_callback is not None:
            progress_callback(msg)

    print("=" * 72)
    print("CausalPulse — End-to-End Context-Aware Causal AI Pipeline (M1-M6)")
    print("=" * 72)

    _emit("[0/6] Ingesting Olist anchor dataset + 27-state external context into DuckDB...")
    meta = build_duckdb(
        db_path=db_path,
        force_synthetic=force_synthetic,
        skip_api=skip_api,
        n_synthetic_orders=n_synthetic_orders,
        raw_dir=raw_dir,
    )
    print(f"      Anchor mode: {meta['anchor_mode']}")
    print(f"      External sources: {meta['external_sources']}")
    print(f"      DuckDB marts: {meta['mart_row_counts']}")

    findings: List[FindingRecord] = []

    _emit("[1/6] Running M1: KPI Tree, Operational Diagnostics & Exact Kitagawa Mix-Shift...")
    findings.extend(run_m1(db_path=db_path))

    _emit("[2/6] Running M2: ruptures PELT Change-Points, STL Anomalies & External Forecast...")
    findings.extend(run_m2(db_path=db_path))

    _emit("[3/6] Running M3: Multi-MDE Power, BH/BY FDR, Bayesian Lift & Synthetic MAE Proof...")
    findings.extend(run_m3(db_path=db_path))

    _emit("[4/6] Running M4: Causal DAG, PSM + Overlap, Strike DiD, ETA=0 RDD & DoWhy Refuters...")
    findings.extend(run_m4(db_path=db_path))

    _emit("[5/6] Running M5: EconML CausalForestDML Segment CATE, IPW Balance & ROI Simulator...")
    findings.extend(run_m5(db_path=db_path))

    # Track 3 -> Track 4 handoff: backfill BH-FDR q-values across M4 causal estimates
    findings = backfill_fdr_on_findings(findings)

    validated = save_findings(findings, FINDINGS_PATH)
    _emit(f"[✓] Validated {len(validated)} canonical 11-key records -> {FINDINGS_PATH.name}")

    _emit("[6/6] Running M6: Executive Briefs (Plain-English & Technical) + Grounding Audit...")
    _, mode_used = generate_executive_brief(
        findings_path=FINDINGS_PATH,
        output_path=BRIEF_PATH,
        provider_override=llm_provider,
        api_key_override=api_key_override,
        tone="both",
        simple_output_path=BRIEF_SIMPLE_PATH,
    )
    _emit(f"[✓] Generated Briefs ({mode_used}) -> {BRIEF_SIMPLE_PATH.name} & {BRIEF_PATH.name}")

    elapsed = round(time.perf_counter() - t0, 1)
    meta["elapsed_seconds"] = elapsed
    meta["n_findings"] = len(validated)
    meta["brief_mode"] = mode_used
    (DETAILS_DIR / "ingestion_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"Pipeline complete in {elapsed:.1f}s! Launch UI with: streamlit run app/main.py")
    print("=" * 72)
    return validated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CausalPulse Capstone pipeline end-to-end.")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic Olist generator even if real CSVs exist.")
    parser.add_argument("--skip-api", action="store_true", help="Skip live REST API calls and use offline cached Parquets.")
    parser.add_argument("--n-orders", type=int, default=12000, help="Synthetic order count (default: 12000).")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH, help="Target DuckDB path.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Optional directory containing the 9 Olist CSVs.")
    parser.add_argument("--llm-provider", type=str, default=None, help="Override LLM_PROVIDER (offline | gemini | openai).")
    args = parser.parse_args()

    run_pipeline(
        db_path=args.db_path,
        force_synthetic=args.synthetic,
        skip_api=args.skip_api,
        n_synthetic_orders=args.n_orders,
        llm_provider=args.llm_provider,
        raw_dir=args.raw_dir,
    )


if __name__ == "__main__":
    main()
