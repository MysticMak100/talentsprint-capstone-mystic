"""End-to-end verification tests for the CausalPulse PoC repository."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_poc import run_pipeline
from src.common.config import BRIEF_PATH, DEFAULT_DB_PATH, DETAILS_DIR, FINDINGS_PATH
from src.common.schema import FindingRecord, load_findings


@pytest.fixture(scope="session", autouse=True)
def ensure_pipeline_ran() -> None:
    if not FINDINGS_PATH.exists() or not DEFAULT_DB_PATH.exists():
        run_pipeline(force_synthetic=True, skip_api=True, n_synthetic_orders=6000)


def test_duckdb_marts_populated() -> None:
    con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
    try:
        for view in (
            "mart_orders_enriched",
            "mart_daily_kpis",
            "mart_causal_panel",
            "mart_uplift_features",
        ):
            count = con.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0]
            assert count > 100, f"Expected >100 rows in {view}, got {count}"
    finally:
        con.close()


def test_findings_json_contract_valid() -> None:
    findings = load_findings(FINDINGS_PATH)
    assert len(findings) >= 6
    expected_modules = {
        "m1_kpi_decomposition",
        "m2_timeseries_forecast",
        "m3_stats_guardrails_fdr",
        "m3_synthetic_benchmark",
        "m4_causal_psm_dowhy",
        "m4_causal_rdd_did",
        "m5_causal_ml_uplift",
    }
    found_modules = {f.module for f in findings}
    assert expected_modules.issubset(found_modules)
    for rec in findings:
        assert isinstance(rec, FindingRecord)
        assert len(rec.business_takeaway) > 20


def test_m1_kitagawa_identity_exact() -> None:
    d = json.loads((DETAILS_DIR / "m1_details.json").read_text(encoding="utf-8"))
    win = d["comparison_windows"]
    assert abs((win["rate_effect_total"] + win["mix_effect_total"]) - win["delta_total"]) < 1e-3


def test_m3_guardrails_and_synthetic_mae_proof() -> None:
    d = json.loads((DETAILS_DIR / "m3_details.json").read_text(encoding="utf-8"))
    assert d["summary"]["n_slices_tested"] >= 20
    bench = d["synthetic_benchmark"]
    assert bench["aipw_causal_mae"] < bench["naive_mae"], "Causal AIPW must beat naive correlation on MAE"
    assert d["overall_bayesian"]["bayesian_prob_positive"] > 0.95


def test_m4_causal_balance_and_placebo_refuter() -> None:
    d = json.loads((DETAILS_DIR / "m4_details.json").read_text(encoding="utf-8"))
    assert d["psm"]["max_smd_after"] < d["psm"]["max_smd_before"]
    assert d["psm"]["att"] > 0.10
    assert d["dowhy"]["placebo_passed"] is True
    assert d["rdd_eta_zero"]["n_obs_in_bandwidth"] > 500


def test_m5_cate_heterogeneity_and_targeted_roi() -> None:
    d = json.loads((DETAILS_DIR / "m5_details.json").read_text(encoding="utf-8"))
    assert d["overall_cf_ate"] > 0.10
    assert d["cate_ratio_high_vs_standard"] > 1.0
    roi_by_name = {r["policy"]: r for r in d["roi_comparison"]}
    assert roi_by_name["CausalForestDML Positive-ROI Policy"]["roi_pct"] > roi_by_name["Blanket Expedite (100% Orders)"]["roi_pct"]


def test_m6_executive_brief_grounded_with_citations() -> None:
    brief = BRIEF_PATH.read_text(encoding="utf-8")
    assert "[m4_causal_psm_dowhy]" in brief
    assert "[m3_synthetic_benchmark]" in brief
    assert "[m5_causal_ml_uplift]" in brief
    assert "Candidate Hypothesis" in brief
