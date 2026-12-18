"""End-to-end verification tests for the integrated 6-track CausalPulse workbench."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.ingest import extract_uploaded_olist_files, inspect_olist_dir
from run_poc import run_pipeline
from src.common.config import (
    BRIEF_PATH,
    BRIEF_SIMPLE_PATH,
    DAG_IMAGE_PATH,
    DEFAULT_DB_PATH,
    DETAILS_DIR,
    EXTERNAL_CACHE_DIR,
    FINDINGS_PATH,
    OLIST_REQUIRED_FILES,
)
from src.common.schema import (
    FindingRecord,
    RefutationChecks,
    StatisticalGuardrail,
    classify_finding_status,
    load_findings,
)
from src.copilot.brief_generator import verify_brief_grounding


@pytest.fixture(scope="session", autouse=True)
def ensure_pipeline_ran() -> None:
    if not FINDINGS_PATH.exists() or not DEFAULT_DB_PATH.exists():
        run_pipeline(force_synthetic=True, skip_api=True, n_synthetic_orders=6000)


# --- Track 1: External cache, DuckDB marts, new 11-param columns, upload helper, Kitagawa ---

def test_weather_cache_covers_all_27_states_and_rolling_rain() -> None:
    pq = EXTERNAL_CACHE_DIR / "weather_daily.parquet"
    assert pq.exists(), "Committed offline weather cache parquet must exist"
    df = pd.read_parquet(pq)
    assert df["state"].nunique() == 27
    assert "rolling_3day_rain_mm" in df.columns
    assert (df["rolling_3day_rain_mm"] >= 0).all()


def test_duckdb_marts_populated_with_upgraded_columns() -> None:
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

        enriched_cols = {r[0] for r in con.execute("DESCRIBE mart_orders_enriched").fetchall()}
        for col in (
            "distance_km",
            "seller_dispatch_delay_days",
            "carrier_transit_days",
            "product_volume_cm3",
            "freight_ratio",
            "is_boleto",
            "seller_precip_mm",
            "rolling_3day_rain_mm",
        ):
            assert col in enriched_cols, f"Missing upgraded column {col} in mart_orders_enriched"

        # DAG guardrail: post-treatment mediators must NOT leak into mart_causal_panel
        causal_cols = {r[0] for r in con.execute("DESCRIBE mart_causal_panel").fetchall()}
        assert "seller_dispatch_delay_days" not in causal_cols
        assert "carrier_transit_days" not in causal_cols
        assert "usd_brl_rate" not in causal_cols
    finally:
        con.close()


def test_upload_extractor_handles_zip_and_blocks_zipslip(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for fname in OLIST_REQUIRED_FILES:
            zf.writestr(f"nested_folder/{fname}", "col1\n1\n")
        zf.writestr("../../evil.csv", "bad\n")
        zf.writestr("notes.txt", "ignore me")

    target = tmp_path / "uploaded"
    report = extract_uploaded_olist_files([("archive.zip", buf.getvalue())], target)
    assert report["is_complete"] is True
    assert len(report["present"]) == 9
    assert not (tmp_path / "evil.csv").exists()
    present, missing = inspect_olist_dir(target)
    assert len(present) == 9 and missing == []


def test_normalize_download_url_supports_github_and_gdrive() -> None:
    from data.ingest import normalize_download_url

    gh = "https://github.com/org/repo/releases/download/v1/olist.zip"
    assert normalize_download_url(gh) == gh
    gd = "https://drive.google.com/file/d/AbC_123-xyz/view?usp=sharing"
    assert "drive.usercontent.google.com/download?id=AbC_123-xyz" in normalize_download_url(gd)


def test_download_olist_zip_streams_and_rejects_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests
    from data.ingest import download_olist_zip_from_url

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for fname in OLIST_REQUIRED_FILES:
            zf.writestr(fname, "a\n1\n")
    zip_bytes = buf.getvalue()

    class _FakeResp:
        def __init__(self, data: bytes, ctype: str) -> None:
            self._data = data
            self.headers = {"Content-Type": ctype}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self) -> None:
            pass

        def iter_content(self, chunk_size: int = 1024):
            for i in range(0, len(self._data), chunk_size):
                yield self._data[i : i + chunk_size]

    monkeypatch.setattr(requests, "get", lambda *a, **kw: _FakeResp(zip_bytes, "application/zip"))
    target = tmp_path / "raw_ok"
    rep = download_olist_zip_from_url("https://example.com/olist.zip", target_dir=target)
    assert rep["is_complete"] is True and len(rep["present"]) == 9

    monkeypatch.setattr(requests, "get", lambda *a, **kw: _FakeResp(b"<html>login</html>", "text/html"))
    with pytest.raises(RuntimeError, match="HTML webpage"):
        download_olist_zip_from_url("https://example.com/olist.zip", target_dir=tmp_path / "raw_bad")


def test_m1_kitagawa_identity_exact_and_ops_diagnostics() -> None:
    d = json.loads((DETAILS_DIR / "m1_details.json").read_text(encoding="utf-8"))
    win = d["comparison_windows"]
    assert abs((win["rate_effect_total"] + win["mix_effect_total"]) - win["delta_total"]) < 1e-3
    ops = d["operational_diagnostics"]
    assert ops["avg_distance_km"] > 0
    assert "avg_carrier_transit_days" in ops
    assert "boleto_share_pct" in ops
    assert len(d["state_decomposition"]) >= 1
    split = d.get("late_root_cause_split", [])
    assert len(split) == 3
    assert abs(sum(r["share_of_late_pct"] for r in split) - 100.0) <= 0.5
    buckets = d.get("delay_buckets", [])
    assert len(buckets) == 7
    assert any(r["bucket"] == "2 days late" for r in buckets)


# --- Track 2: Time-series, PELT, STL, rolling rain, holdout forecast ---

def test_m2_timeseries_and_holdout_forecast() -> None:
    d = json.loads((DETAILS_DIR / "m2_details.json").read_text(encoding="utf-8"))
    assert len(d["daily_series"]) > 100
    assert len(d["forecast_holdout"]) >= 20
    assert d["rmse_baseline"] >= 0 and d["rmse_external"] >= 0
    assert "avg_rolling_3day_rain_mm" in d["daily_series"][0]
    assert "late_rate_7d" in d["daily_series"][0]
    assert "r_squared" in d["exploratory_driver_ols"]
    assert "dropped_collinear" in d["exploratory_driver_ols"]
    eta_pad = d.get("strike_eta_padding", {})
    assert isinstance(eta_pad, dict)
    if eta_pad:
        assert "padding_delta_days" in eta_pad and len(eta_pad.get("zoom_series", [])) >= 10


# --- Track 3: Guardrails, multi-MDE sensitivity, synthetic MAE, FDR backfill ---

def test_m3_guardrails_and_synthetic_mae_proof() -> None:
    d = json.loads((DETAILS_DIR / "m3_details.json").read_text(encoding="utf-8"))
    assert d["summary"]["n_slices_tested"] >= 20
    bench = d["synthetic_benchmark"]
    assert bench["aipw_causal_mae"] < bench["naive_mae"], "Causal AIPW must beat naive correlation on MAE"
    assert d["overall_bayesian"]["bayesian_prob_positive"] > 0.95
    assert len(d["mde_sensitivity"]) == 3


# --- Track 4: DAG image, dynamic DAG, DirectLiNGAM draft, PSM balance, overlap, placebo refuter ---

def test_m4_dag_image_exists() -> None:
    assert DAG_IMAGE_PATH.exists() and DAG_IMAGE_PATH.stat().st_size > 10_000


def test_m4_causal_balance_overlap_and_placebo_refuter() -> None:
    d = json.loads((DETAILS_DIR / "m4_details.json").read_text(encoding="utf-8"))
    assert d["psm"]["max_smd_after"] < d["psm"]["max_smd_before"]
    assert d["psm"]["att"] > 0.10
    assert d["psm"]["overlap"]["min_25_per_arm_passed"] is True
    assert d["dowhy"]["placebo_passed"] is True
    assert d["rdd_eta_zero"]["n_obs_in_bandwidth"] > 500
    assert len(d["rdd_eta_zero"]["bandwidth_sensitivity"]) == 3
    dag = d.get("dag", {})
    assert len(dag.get("active_confounders", [])) >= 5
    assert "digraph" in dag.get("dot", "")
    disc = d.get("discovered_dag", {})
    assert disc.get("exploratory_draft_requires_human_review") is True
    assert disc.get("status") in ("ok", "skipped", "unavailable")


def test_m4_fdr_backfilled_by_track3() -> None:
    findings = {f.module: f for f in load_findings(FINDINGS_PATH)}
    for mod in ("m4_causal_psm_dowhy", "m4_causal_did_strike", "m4_causal_rdd_did"):
        assert mod in findings
        assert findings[mod].statistical_guardrail.fdr_adjusted_q is not None


# --- Track 5: CausalForestDML, overlap/IPW balance, 5-policy ROI, slider payload ---

def test_m5_cate_heterogeneity_overlap_and_targeted_roi() -> None:
    d = json.loads((DETAILS_DIR / "m5_details.json").read_text(encoding="utf-8"))
    assert d["overall_cf_ate"] > 0.10
    assert d["overlap_and_balance"]["min_25_per_arm_passed"] is True
    assert d["overlap_and_balance"]["max_smd_ipw"] >= 0.0
    roi_by_name = {r["policy"]: r for r in d["roi_comparison"]}
    assert "Weather / Holiday Risk Policy" in roi_by_name
    assert len(roi_by_name) == 5
    assert (
        roi_by_name["CausalForestDML Positive-ROI Policy"]["roi_pct"]
        > roi_by_name["Blanket Expedite (100% Orders)"]["roi_pct"]
    )
    assert len(d["scored_holdout_sample"]) >= 500
    assert len(d["gain_curve"]) == 11


# --- Track 6: Schema contract, finite-float validation, badges, grounding audit ---

def test_findings_json_contract_valid() -> None:
    findings = load_findings(FINDINGS_PATH)
    assert len(findings) >= 8
    expected_modules = {
        "m1_kpi_decomposition",
        "m2_timeseries_forecast",
        "m3_stats_guardrails_fdr",
        "m3_synthetic_benchmark",
        "m4_causal_psm_dowhy",
        "m4_causal_did_strike",
        "m4_causal_rdd_did",
        "m5_causal_ml_uplift",
    }
    assert expected_modules.issubset({f.module for f in findings})
    for rec in findings:
        assert isinstance(rec, FindingRecord)
        assert len(rec.business_takeaway) > 20


def test_schema_rejects_extra_keys_and_non_finite_values() -> None:
    base = {
        "module": "m1_test",
        "business_question": "Does late delivery raise 1-star reviews?",
        "method": "Test method",
        "segment": "All",
        "external_context_controlled": [],
        "naive_estimate": 0.1,
        "causal_estimate": 0.08,
        "ci_95": [0.05, 0.11],
        "statistical_guardrail": {},
        "refutation_checks": {},
        "business_takeaway": "Valid finding record for contract testing.",
    }
    with pytest.raises(ValidationError):
        FindingRecord.model_validate({**base, "unexpected_key": 123})
    with pytest.raises(ValidationError):
        FindingRecord.model_validate({**base, "causal_estimate": float("nan")})
    with pytest.raises(ValidationError):
        FindingRecord.model_validate({**base, "ci_95": [0.2, 0.1]})


def test_approval_badge_classification() -> None:
    common = dict(
        module="m4_test",
        business_question="Test causal question?",
        method="PSM",
        segment="All",
        business_takeaway="A valid test takeaway string.",
    )
    approved = FindingRecord(
        **common,
        statistical_guardrail=StatisticalGuardrail(p_value=0.001, fdr_adjusted_q=0.002),
        refutation_checks=RefutationChecks(
            placebo_treatment_passed=True, random_common_cause_passed=True, covariate_balance_max_smd=0.05
        ),
    )
    review = FindingRecord(
        **common,
        statistical_guardrail=StatisticalGuardrail(p_value=0.80, fdr_adjusted_q=0.80),
        refutation_checks=RefutationChecks(
            placebo_treatment_passed=True, random_common_cause_passed=True, covariate_balance_max_smd=0.05
        ),
    )
    diag = FindingRecord(**common)
    assert classify_finding_status(approved) == "Approved"
    assert classify_finding_status(review) == "Needs Review"
    assert classify_finding_status(diag) == "Diagnostic / Benchmark"


def test_m6_executive_brief_grounded_with_citations() -> None:
    findings = load_findings(FINDINGS_PATH)
    brief = BRIEF_PATH.read_text(encoding="utf-8")
    assert "[m4_causal_psm_dowhy]" in brief
    assert "[m3_synthetic_benchmark]" in brief
    assert "Candidate Hypothesis" in brief
    audit = verify_brief_grounding(brief, findings)
    assert audit["all_citations_valid"] is True
    assert audit["unknown_citations"] == []


def test_m6_simple_brief_exists_and_avoids_jargon() -> None:
    import re

    assert BRIEF_SIMPLE_PATH.exists(), "Plain-English executive brief must be generated"
    simple = BRIEF_SIMPLE_PATH.read_text(encoding="utf-8")
    assert len(simple) > 300
    assert "The Bottom Line" in simple
    assert "Ideas to Test Next" in simple
    for jargon in ("AIPW", "BH-FDR", "BY-FDR", "Kitagawa", "SMD", "CATE", "DiD", "RDD", "PSM", "PELT", "IPW"):
        assert jargon not in simple, f"Unexpected jargon '{jargon}' found in executive_brief_simple.md"
    assert not re.search(r"\bpp\b", simple), "Unexpected abbreviation 'pp' in executive_brief_simple.md"
    assert not re.search(r"\[m\d+_[a-z_]+\]", simple), "Unexpected module citation bracket in simple brief"


def test_streamlit_ingestion_metadata_audit() -> None:
    meta = json.loads((DETAILS_DIR / "ingestion_metadata.json").read_text(encoding="utf-8"))
    dq = meta["data_quality"]
    assert dq["raw_orders_rows"] >= dq["delivered_reviewed_orders"] > 100
    assert dq["weather_states_covered"] == 27
    assert meta.get("elapsed_seconds", 0) >= 0


def test_streamlit_app_renders_cleanly_without_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit AppTest (Simple view) raised: {at.exception}"
    assert len(at.tabs) == 0, "Default Business Summary (Simple) view should be a single clean page"

    at.radio(key="dashboard_view_mode").set_value("Technical Deep-Dive (All 6 Tracks)").run()
    assert not at.exception, f"Streamlit AppTest (Technical view) raised: {at.exception}"
    assert len(at.tabs) == 6
