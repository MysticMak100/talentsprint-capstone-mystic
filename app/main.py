"""CausalPulse Multi-Tab Streamlit Workbench (Option 2: Load Dataset & Run Analysis Live).

Owner: Track 6 (App shell & integration); each analyst owns their corresponding `app/tabs/tab_m*.py`.
Launch locally: `streamlit run app/main.py`
Deploy: Hugging Face Spaces (recommended for live ML compute, 16 GB free RAM) or Streamlit Community Cloud.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.tabs import tab_m1, tab_m2, tab_m3, tab_m4, tab_m5, tab_m6, tab_simple
from data.ingest import (
    download_olist_zip_from_url,
    extract_uploaded_olist_files,
    has_real_olist_csvs,
    inspect_olist_dir,
)
from run_poc import run_pipeline
from src.common.config import (
    BRIEF_PATH,
    BRIEF_SIMPLE_PATH,
    DEFAULT_OLIST_DATA_URL,
    DETAILS_DIR,
    FINDINGS_PATH,
    OLIST_REQUIRED_FILES,
    RAW_DATA_DIR,
    UPLOADED_DATA_DIR,
)
from src.common.schema import classify_finding_status, load_findings

st.set_page_config(
    page_title="CausalPulse — Context-Aware Causal AI Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_secret_or_env(name: str, default: str | None = None) -> str | None:
    """Safely read an optional setting from Streamlit secrets or environment variables."""
    try:
        val = st.secrets.get(name, None)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(name, "").strip()
    return env_val if env_val else default


def _get_secret_api_key(provider: str) -> str | None:
    """Safely read optional LLM API key from Streamlit secrets if deployed in the cloud."""
    key_name = "GEMINI_API_KEY" if provider == "gemini" else ("OPENAI_API_KEY" if provider == "openai" else "")
    return _get_secret_or_env(key_name) if key_name else None


def _clear_outputs() -> None:
    """Remove generated summary outputs so the workbench resets to the clean Ready-to-Run view."""
    for p in (FINDINGS_PATH, BRIEF_PATH, BRIEF_SIMPLE_PATH):
        if p.exists():
            p.unlink()
    if DETAILS_DIR.exists():
        for child in DETAILS_DIR.glob("*.json"):
            child.unlink()


def _execute_live_pipeline(
    *,
    force_synthetic: bool,
    raw_dir: Path | None,
    n_orders: int,
    skip_api: bool,
    llm_provider: str,
    auto_download_url: str | None = None,
) -> None:
    api_key = _get_secret_api_key(llm_provider)
    with st.status("Running CausalPulse end-to-end (M1 → M6)...", expanded=True) as status:
        try:
            if auto_download_url and raw_dir is not None and not has_real_olist_csvs(raw_dir):
                st.write("⬇️ Downloading preloaded Real Kaggle Olist dataset (~44 MB ZIP)...")
                download_olist_zip_from_url(url=auto_download_url, target_dir=raw_dir)
                st.write("✅ Extracted all 9/9 real Olist CSVs into `data/raw/` (cached for this session).")

            def _on_step(msg: str) -> None:
                st.write(msg)

            run_pipeline(
                force_synthetic=force_synthetic,
                skip_api=skip_api,
                n_synthetic_orders=n_orders,
                llm_provider=llm_provider,
                api_key_override=api_key,
                raw_dir=raw_dir,
                progress_callback=_on_step,
            )
            status.update(label="Analysis complete! Refreshing all 6 tabs...", state="complete", expanded=False)
            st.rerun()
        except Exception as exc:
            status.update(label="Pipeline failed — see error details below.", state="error", expanded=True)
            st.error(f"Execution error: {exc}")


st.title("CausalPulse: Context-Aware Causal AI & Root-Cause Workbench")
st.caption(
    "Olist Brazilian E-Commerce (2016–2018, CC BY-NC-SA 4.0) + Open-Meteo 27-State Weather & 3-Day Rain + "
    "Nager.Date Holidays + FRED Macro | 100% Open-Source"
)

raw_present, raw_missing = inspect_olist_dir(RAW_DATA_DIR)
raw_ready = len(raw_missing) == 0
preload_url = _get_secret_or_env("OLIST_DATA_URL", DEFAULT_OLIST_DATA_URL)

# Sidebar: 3-step live dataset loader & pipeline runner
with st.sidebar:
    st.header("1. Load Dataset")
    mode_options = [
        "Preloaded Real Olist (95,824 orders)",
        "Upload Olist ZIP or 9 CSVs",
        "Built-in Synthetic Olist (Demo)",
    ]
    data_mode = st.radio("Choose input source", mode_options, index=0)

    selected_raw_dir: Path | None = None
    auto_dl_url: str | None = None
    force_synth = False
    n_synth_orders = 5000
    can_run = True

    if data_mode == mode_options[0]:
        selected_raw_dir = RAW_DATA_DIR
        if raw_ready:
            st.success(f"Ready: all {len(OLIST_REQUIRED_FILES)}/9 real Olist CSVs loaded in `data/raw/`.")
        else:
            auto_dl_url = preload_url
            st.info(
                "Ready for 1-click run! Clicking **Run Full Analysis** below will automatically download "
                "all **9 real Kaggle Olist CSVs** (~44 MB ZIP, CC BY-NC-SA 4.0) into this session — "
                "no manual upload needed."
            )
            with st.expander("Advanced: override dataset ZIP URL"):
                custom_url = st.text_input(
                    "Direct ZIP or Google Drive file URL",
                    value=preload_url or "",
                    help="Defaults to the read-only GitHub Release bundle (never committed to Git).",
                )
                auto_dl_url = custom_url.strip() or preload_url

    elif data_mode == mode_options[1]:
        selected_raw_dir = UPLOADED_DATA_DIR
        st.caption("Upload the single Kaggle `archive.zip` (~44 MB) **or** select all 9 Olist CSV files (up to 250 MB).")
        uploaded_files = st.file_uploader(
            "Drop Olist ZIP or CSV files",
            type=["zip", "csv"],
            accept_multiple_files=True,
            key="olist_uploader",
        )
        if uploaded_files:
            upload_sig = tuple(sorted((f.name, f.size) for f in uploaded_files))
            if st.session_state.get("_last_upload_sig") != upload_sig:
                with st.spinner("Validating & extracting uploaded Olist files..."):
                    payload = [(f.name, f.getvalue()) for f in uploaded_files]
                    report = extract_uploaded_olist_files(payload, UPLOADED_DATA_DIR)
                st.session_state["_last_upload_sig"] = upload_sig
                if report["saved"]:
                    st.toast(f"Saved {len(report['saved'])} Olist CSV file(s).", icon="✅")
                if report["ignored"]:
                    st.caption(f"Ignored non-Olist file(s): {', '.join(report['ignored'][:4])}")

        up_present, up_missing = inspect_olist_dir(UPLOADED_DATA_DIR)
        if len(up_missing) == 0:
            st.success(f"Ready: {len(up_present)}/9 Olist CSVs staged for live analysis!")
        else:
            can_run = False
            st.info(f"Staged **{len(up_present)}/9** required CSVs.")
            with st.expander("Required 9-file checklist", expanded=(len(up_present) > 0)):
                for fname in OLIST_REQUIRED_FILES:
                    icon = "✅" if fname in up_present else "⬜"
                    st.markdown(f"{icon} `{fname}`")

    else:
        force_synth = True
        n_synth_orders = st.slider(
            "Synthetic order count",
            min_value=2000,
            max_value=12000,
            value=5000,
            step=1000,
            help="Generates computer-simulated Olist-shaped CSVs with known rain/holiday/strike confounding.",
        )
        st.caption("Simulated test data (zero download needed — ~10–15s).")

    st.divider()
    st.header("2. External Context & Brief")
    skip_api = st.checkbox(
        "Use cached weather / holidays / FRED",
        value=True,
        help="Uses the committed 27-state live Parquet cache (fast & offline-safe). Uncheck to query APIs live.",
    )
    llm_provider = st.selectbox("Executive Brief Mode", ["offline", "gemini", "openai"], index=0)

    st.divider()
    st.header("3. Run Analysis")
    run_clicked = st.button(
        "▶ Run Full Analysis (M1 → M6)",
        type="primary",
        width="stretch",
        disabled=not can_run,
    )
    if FINDINGS_PATH.exists():
        if st.button("Clear Output Results", width="stretch"):
            _clear_outputs()
            st.rerun()

    meta_path = DETAILS_DIR / "ingestion_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("Data Provenance")
        st.markdown(f"**Anchor:** `{meta.get('anchor_mode', 'unknown')}`")
        if meta.get("elapsed_seconds") is not None:
            st.markdown(f"**Runtime:** `{meta['elapsed_seconds']}s`")
        for k, v in meta.get("external_sources", {}).items():
            st.markdown(f"- **{k}:** `{v}`")
        dq = meta.get("data_quality", {})
        if dq:
            with st.expander("Data Quality Audit"):
                st.markdown(f"- Raw orders: **{dq.get('raw_orders_rows', 0):,}**")
                st.markdown(f"- Delivered w/ review: **{dq.get('delivered_reviewed_orders', 0):,}**")
                st.markdown(f"- Duplicate reviews deduped: **{dq.get('duplicate_reviews_deduped', 0):,}**")
                st.markdown(f"- Unique zip prefixes: **{dq.get('unique_zip_prefixes', 0):,}**")
                st.markdown(f"- Weather states covered: **{dq.get('weather_states_covered', 0)}**")
                st.markdown(f"- Date span: `{dq.get('date_min', '')}` → `{dq.get('date_max', '')}`")
        with st.expander("DuckDB Mart Row Counts"):
            for k, v in meta.get("mart_row_counts", {}).items():
                st.markdown(f"- `{k}`: **{v:,}**")

if run_clicked:
    _execute_live_pipeline(
        force_synthetic=force_synth,
        raw_dir=selected_raw_dir,
        n_orders=n_synth_orders,
        skip_api=skip_api,
        llm_provider=llm_provider,
        auto_download_url=auto_dl_url,
    )

# Clean Option 2 landing view when no outputs have been computed yet
if not FINDINGS_PATH.exists():
    st.info(
        "### Ready to Analyze — 1-Click Real Olist or Custom Upload\n"
        "1. Keep **Preloaded Real Olist (95,824 orders)** selected in the left sidebar (auto-downloads the 9 real "
        "Kaggle CSVs on first click), **or** switch to upload your own `archive.zip` / 9 CSVs, **or** try the "
        "**Built-in Synthetic Olist (Demo)**.\n"
        "2. Click **▶ Run Full Analysis (M1 → M6)** to build the DuckDB warehouse and run all 6 modules live.\n"
        "3. Start on the jargon-free **Business Summary (Simple)** view for instant takeaways and actions, "
        "or switch to **Technical Deep-Dive (All 6 Tracks)** for the live causal DAG, stats checks, and full charts."
    )
    cols = st.columns(3)
    cards = [
        ("Track 1 · Data & Mix-Shift (M1)", "9-table DuckDB ETL, 27-state weather + 3-day rolling rain, Haversine distance, seller vs. carrier delay, and exact Kitagawa mix-shift."),
        ("Track 2 · Time-Series (M2)", "ruptures PELT regime breaks, STL anomaly detection, May 2018 ETA-padding zoom, out-of-time Ridge forecasting, and exploratory weather/macro drivers."),
        ("Track 3 · Stats Guardrails (M3)", "Multi-MDE power checks (+3/+5/+10pp), BH-FDR vs. BY vs. Bonferroni, analytical Bayesian lift, and synthetic ground-truth MAE proof."),
        ("Track 4 · Causal Inference (M4)", "Live interactive Plotly DAG + exploratory DirectLiNGAM draft, 1:1 PSM + overlap checks, May 2018 strike DiD, ETA = 0 RDD, and DoWhy refuters."),
        ("Track 5 · Causal ML & ROI (M5)", "Out-of-sample EconML CausalForestDML, IPW balance & overlap, gain curve, and live 5-policy interactive ROI sliders."),
        ("Track 6 · Copilot & Audit (M6)", "Strict 11-key JSON schema audit, Approved / Needs Review badges, citation verifier, and both Plain-English & Technical executive briefs."),
    ]
    for i, (title, body) in enumerate(cards):
        with cols[i % 3]:
            st.markdown(f"**{title}**")
            st.caption(body)
    st.stop()

findings = load_findings(FINDINGS_PATH)
findings_by_mod = {f.module: f for f in findings}


def _load_detail(name: str) -> dict:
    p = DETAILS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


m1_det = _load_detail("m1_details.json")
m2_det = _load_detail("m2_details.json")
m3_det = _load_detail("m3_details.json")
m4_det = _load_detail("m4_details.json")
m5_det = _load_detail("m5_details.json")
m6_det = _load_detail("m6_details.json")
meta_summary = _load_detail("ingestion_metadata.json")
brief_md = BRIEF_PATH.read_text(encoding="utf-8") if BRIEF_PATH.exists() else ""
if BRIEF_SIMPLE_PATH.exists():
    brief_simple_md = BRIEF_SIMPLE_PATH.read_text(encoding="utf-8")
else:
    from src.copilot.brief_generator import render_plain_english_brief

    brief_simple_md = render_plain_english_brief(findings, m1=m1_det, m2=m2_det, m3=m3_det, m4=m4_det, m5=m5_det)

view_mode = st.radio(
    "Dashboard View",
    ["Business Summary (Simple)", "Technical Deep-Dive (All 6 Tracks)"],
    index=0,
    horizontal=True,
    key="dashboard_view_mode",
    help="Start in Business Summary for plain-English answers, or switch to Technical Deep-Dive to inspect every track.",
)

if view_mode == "Business Summary (Simple)":
    tab_simple.render(
        findings=findings,
        m1=m1_det,
        m2=m2_det,
        m3=m3_det,
        m4=m4_det,
        m5=m5_det,
        brief_simple_md=brief_simple_md,
        meta=meta_summary,
    )
else:
    # Top run-summary ribbon (technical deep-dive view)
    statuses = [classify_finding_status(f) for f in findings]
    n_approved = sum(1 for s in statuses if s == "Approved")
    n_review = sum(1 for s in statuses if s == "Needs Review")
    n_diag = sum(1 for s in statuses if s == "Diagnostic / Benchmark")
    s1, s2, s3, s4 = st.columns(4)
    anchor_label = "Real Kaggle Olist" if meta_summary.get("anchor_mode") == "real_kaggle_olist" else "Synthetic Olist Demo"
    s1.metric("Active Dataset", anchor_label)
    s2.metric("Orders in Mart", f"{meta_summary.get('mart_row_counts', {}).get('mart_orders_enriched', 0):,}")
    s3.metric("Weather States", f"{meta_summary.get('data_quality', {}).get('weather_states_covered', 0)} / 27")
    s4.metric("Guardrail Badges", f"{n_approved} Approved", f"{n_review} Review · {n_diag} Diagnostic", delta_color="off")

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
        tab_m1.render(m1_det, findings_by_mod.get("m1_kpi_decomposition"))

    with t2:
        tab_m2.render(m2_det, findings_by_mod.get("m2_timeseries_forecast"))

    with t3:
        tab_m3.render(
            m3_det,
            findings_by_mod.get("m3_stats_guardrails_fdr"),
            findings_by_mod.get("m3_synthetic_benchmark"),
        )

    with t4:
        tab_m4.render(
            m4_det,
            findings_by_mod.get("m4_causal_psm_dowhy"),
            findings_by_mod.get("m4_causal_rdd_did"),
            findings_by_mod.get("m4_causal_did_strike"),
        )

    with t5:
        tab_m5.render(m5_det, findings_by_mod.get("m5_causal_ml_uplift"))

    with t6:
        tab_m6.render(findings, brief_md, m6_det, brief_simple_md=brief_simple_md)
