# CausalPulse Capstone — Context-Aware Causal AI & Root-Cause Analytics (PoC)

A **100% open-source, portable** Proof of Concept repository designed for a **6-analyst data team**. CausalPulse joins internal Brazilian e-commerce logs (**Olist 2016–2018**) with live, keyless external context (**Open-Meteo Weather**, **Nager.Date Public Holidays**, and **FRED Macroeconomic CSVs**) inside **DuckDB**, separates real root causes from external confounding and statistical noise, estimates segment-level **CATE & targeting ROI**, and narrates only schema-validated evidence via a **citation-grounded Executive Brief Copilot**.

---

## Quick Start (Zero-Config Out of the Box)

> Requires **Python 3.11 or 3.12** (tested cleanly on Python 3.12 with `dowhy`, `econml`, `scikit-learn`, `ruptures`, `duckdb`, and `streamlit`).

```bash
# 1. Clone and enter the repository
git clone https://github.com/MysticMak100/talentsprint-capstone-mystic.git
cd talentsprint-capstone-mystic

# 2. Create a clean virtual environment & install verified pinned dependencies
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Run the entire end-to-end PoC pipeline (auto-generates synthetic Olist data if real CSVs aren't present)
python run_poc.py                  # Add `--skip-api` to run 100% offline from cached Parquets

# 4. Launch the 6-tab interactive Streamlit workbench
streamlit run app/main.py

# 5. Run the automated verification suite
pytest -v
```

### Swapping In Real Kaggle Olist CSVs (Drop-In Support)
1. Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (9 CSVs, ~45 MB zipped).
2. Unzip all 9 CSVs directly into `data/raw/` (this folder is `.gitignore`d so raw data never bloats Git).
3. Re-run `python run_poc.py` — `data/ingest.py` automatically detects the real Kaggle CSVs and rebuilds `data/causalpulse.duckdb` with the exact same SQL mart views!

*(To force synthetic mode even when real CSVs are in `data/raw/`, pass `python run_poc.py --synthetic`.)*

### Optional Live LLM Copilot Mode (M6)
By default, **M6** runs in `offline` mode (a deterministic grounded template citing exact verified metrics from `outputs/findings.json` — zero API keys needed). To enable live Gemini or OpenAI narration:
```bash
cp .env.example .env
# Edit .env: set LLM_PROVIDER=gemini (or openai) and paste your API key
python run_poc.py
```

---

## Architecture & Repository Layout

All six modules stay cleanly decoupled through **DuckDB SQL marts** upstream (`sql/`) and one **strict 11-key JSON contract** downstream (`outputs/findings.json`, validated via Pydantic in `src/common/schema.py`):

```text
causalpulse-capstone/
├── data/
│   ├── generate_sample.py          # Zero-config synthetic Olist generator (rain + holiday + May 2018 strike)
│   ├── fetch_external.py           # Keyless Open-Meteo, Nager.Date & FRED Parquet fetcher + offline cache
│   ├── ingest.py                   # Loads real data/raw/ Olist CSVs OR synthetic fallback -> DuckDB + SQL marts
│   └── external_cache/             # Small committed Parquet fallbacks for guaranteed offline runs
├── sql/
│   ├── 01_mart_orders_enriched.sql # Deduplicated Olist orders + items + reviews + geo + daily weather/holidays
│   ├── 02_mart_daily_kpis.sql      # Daily KPI time series + external weather/holiday/strike + monthly FRED macro
│   ├── 03_mart_causal_panel.sql    # Clean order-level causal panel (DAG-safe: NO mediators/colliders/monthly macro)
│   └── 04_mart_uplift_features.sql # Clean pre-treatment numeric matrix for EconML CausalForestDML
├── src/
│   ├── common/schema.py            # Shared 11-key Pydantic contract for outputs/findings.json
│   ├── diagnostics/
│   │   ├── kpi_decomposition.py    # M1: KPI tree + exact Kitagawa mix-shift contribution analysis
│   │   └── timeseries_forecast.py  # M2: ruptures PELT change-points + STL anomalies + external-signal forecast
│   ├── stats_guardrails/
│   │   └── guardrails.py           # M3: Fixed-MDE power, BH-FDR (25+ slices), scipy/numpy Bayesian lift, MAE proof
│   ├── causal_inference/
│   │   └── causal_engine.py        # M4: Domain DAG, Naive vs PSM/DiD, ETA=0 RDD, DoWhy placebo & RCC refuters
│   ├── causal_ml/
│   │   └── uplift_engine.py        # M5: EconML CausalForestDML segment CATE + held-out targeting ROI table
│   └── copilot/
│       └── brief_generator.py      # M6: Provider-agnostic .env LLM adapter + deterministic offline grounded brief
├── app/
│   ├── main.py                     # 6-tab Streamlit workbench shell
│   └── tabs/tab_m1.py ... tab_m6.py# One isolated tab file per track (zero merge conflicts!)
├── docs/                           # Per-track Phase 1 prep & architecture specs
├── memos/                          # Final 1-page analytical memos + 10-slide executive deck
├── outputs/                        # Generated findings.json, executive_brief.md & chart details
├── tests/test_pipeline.py          # End-to-end pytest verification suite
├── run_poc.py                      # Single-command PoC orchestrator
└── requirements.txt                # Verified, pinned, conflict-free dependencies
```

---

## 6-Track Ownership & GitHub Branching Workflow

Each analyst owns **one independent branch**, **one Python module**, **one Streamlit tab file**, and **one Phase 1 prep doc** — no direct edits to `main` (use peer-reviewed Pull Requests):

| Track | Git Branch | Primary Files Owned | PoC Pillar Delivered |
| :--- | :--- | :--- | :--- |
| **Track 1** | `track-1-data` | `data/fetch_external.py`, `data/ingest.py`, `sql/`, `src/diagnostics/kpi_decomposition.py`, `app/tabs/tab_m1.py` | Cached APIs, DuckDB marts, KPI tree & Kitagawa mix-shift |
| **Track 2** | `track-2-timeseries` | `src/diagnostics/timeseries_forecast.py`, `app/tabs/tab_m2.py` | `ruptures` PELT breaks, STL anomalies & external forecast |
| **Track 3** | `track-3-stats` | `data/generate_sample.py`, `src/stats_guardrails/guardrails.py`, `app/tabs/tab_m3.py` | Power check, BH/BY FDR, analytical Bayesian lift & synthetic MAE proof |
| **Track 4** | `track-4-causal` | `src/causal_inference/causal_engine.py`, `app/tabs/tab_m4.py` | Domain DAG, Naive vs PSM/DiD, ETA=0 RDD & DoWhy refuters |
| **Track 5** | `track-5-uplift` | `src/causal_ml/uplift_engine.py`, `app/tabs/tab_m5.py` | `EconML` `CausalForestDML` CATE & targeting ROI comparison |
| **Track 6** | `track-6-app` | `src/common/schema.py`, `src/copilot/brief_generator.py`, `run_poc.py`, `app/main.py`, `app/tabs/tab_m6.py` | JSON schema, grounded LLM adapter, pipeline & Streamlit shell |

---

## Team Knowledge Transfer (KT) Session Guide (90 Minutes)

Once all 6 PoC components are merged and `python run_poc.py && pytest -v` passes on `main`, hold a structured **90-minute peer KT session** before expanding into Weeks 2–4:

1. **00–10 min — Shared Spine Walkthrough:** Review `data/causalpulse.duckdb`, the 4 SQL marts, the Olist confounding story (rain + holidays + May 2018 strike), and the 11-key `outputs/findings.json` contract.
2. **10–70 min — Six 10-Minute Module Walkthroughs (Same Format for Every Track):**
   - *2 min:* Business question & why naive analytics misleads here.
   - *4 min:* Live code walkthrough (DuckDB mart input -> core algorithm -> JSON finding).
   - *2 min:* Statistical/causal assumptions & failure modes (power/FDR, DAG colliders, honest splitting, citation grounding).
   - *2 min:* Walk through the inline `TODO(full-solution)` checklist inside your module docstring for Weeks 2–4.
3. **70–85 min — End-to-End Demo & Cross-Module Q&A:** Run `run_poc.py` -> walk all 6 Streamlit tabs -> inspect how M1–M5 feed M6's grounded brief.
4. **85–90 min — Shadow Pairing:** Assign each track a peer shadow reviewer for the Week 3 Red-Team Audit (checking for target leakage, collider conditioning, p-hacking, and numeric grounding).
