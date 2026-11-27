"""CausalPulse Multi-Tab Streamlit Workbench.

Owner: Track 6 (App shell & integration); each analyst owns their corresponding `app/tabs/tab_m*.py`.
Launch: `streamlit run app/main.py`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.tabs import tab_m1, tab_m2, tab_m3, tab_m4, tab_m5, tab_m6
from run_poc import run_pipeline
from src.common.config import BRIEF_PATH, DETAILS_DIR, FINDINGS_PATH
from src.common.schema import load_findings

st.set_page_config(
    page_title="CausalPulse — Context-Aware Causal AI Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("CausalPulse: Context-Aware Causal AI & Root-Cause Workbench")
st.caption("Olist Brazilian E-Commerce (2016-2018) + Open-Meteo Weather + Nager.Date Holidays + FRED Macro | 100% Open-Source")

# Sidebar controls
with st.sidebar:
    st.header("Pipeline Controls")
    skip_api = st.checkbox("Use offline external cache (--skip-api)", value=True)
    force_synth = st.checkbox("Force synthetic Olist generator", value=False)
    if st.button("Re-run Full PoC Pipeline", type="primary"):
        with st.spinner("Running DuckDB ELT + M1-M6 engines..."):
            run_pipeline(force_synthetic=force_synth, skip_api=skip_api)
        st.success("Pipeline finished! Refreshing charts...")
        st.rerun()

    st.divider()
    meta_path = DETAILS_DIR / "ingestion_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        st.subheader("Data Provenance")
        st.markdown(f"**Anchor:** `{meta.get('anchor_mode', 'unknown')}`")
        for k, v in meta.get("external_sources", {}).items():
            st.markdown(f"- **{k}:** `{v}`")
        st.subheader("DuckDB Mart Rows")
        for k, v in meta.get("mart_row_counts", {}).items():
            st.markdown(f"- `{k}`: **{v:,}**")

# Auto-run PoC if outputs do not exist yet
if not FINDINGS_PATH.exists():
    st.info("No `outputs/findings.json` found yet. Click **Re-run Full PoC Pipeline** in the sidebar or run `python run_poc.py`.")
    st.stop()

findings = load_findings(FINDINGS_PATH)
findings_by_mod = {f.module: f for f in findings}


def _load_detail(name: str) -> dict:
    p = DETAILS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


t1, t2, t3, t4, t5, t6 = st.tabs(
    [
        "1. KPI Tree & Mix-Shift (M1)",
        "2. Time-Series & Forecast (M2)",
        "3. Stats Guardrails & MAE (M3)",
        "4. Causal DAG, PSM & RDD (M4)",
        "5. Uplift CATE & ROI (M5)",
        "6. Grounded AI Brief (M6)",
    ]
)

with t1:
    tab_m1.render(_load_detail("m1_details.json"), findings_by_mod.get("m1_kpi_decomposition"))

with t2:
    tab_m2.render(_load_detail("m2_details.json"), findings_by_mod.get("m2_timeseries_forecast"))

with t3:
    tab_m3.render(
        _load_detail("m3_details.json"),
        findings_by_mod.get("m3_stats_guardrails_fdr"),
        findings_by_mod.get("m3_synthetic_benchmark"),
    )

with t4:
    tab_m4.render(
        _load_detail("m4_details.json"),
        findings_by_mod.get("m4_causal_psm_dowhy"),
        findings_by_mod.get("m4_causal_rdd_did"),
    )

with t5:
    tab_m5.render(_load_detail("m5_details.json"), findings_by_mod.get("m5_causal_ml_uplift"))

with t6:
    brief_md = BRIEF_PATH.read_text(encoding="utf-8") if BRIEF_PATH.exists() else ""
    tab_m6.render(findings, brief_md, _load_detail("m6_details.json"))
