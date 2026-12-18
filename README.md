# CausalPulse Capstone — Context-Aware Causal AI & Root-Cause Analytics

A **100% open-source, portable** interactive analytics workbench integrating all **6 analytical tracks**. CausalPulse joins **Olist Brazilian E-Commerce** logs (2016–2018) with live, keyless external context (**Open-Meteo 27-state Weather & 3-Day Rolling Rain**, **Nager.Date Public Holidays**, and **FRED Macroeconomic CSVs**) inside **DuckDB**, separates true root causes from external confounding and statistical noise, estimates out-of-sample segment **CATE & live interactive targeting ROI**, and narrates only schema-validated evidence via a **citation-grounded Executive Brief Copilot**.

---

## What's Inside (All 6 Integrated Tracks)

| Track | Module & UI Tab | Key Capabilities |
| :--- | :--- | :--- |
| **Track 1** | `data/fetch_external.py`, `data/ingest.py`, `sql/`, `src/diagnostics/kpi_decomposition.py`, `app/tabs/tab_m1.py` | 1-call batched Open-Meteo weather across **all 27 Brazilian state capitals + Campinas** (buyer & seller rain + **3-day rolling rain**), compact DuckDB geolocation aggregation, Haversine `distance_km`, **seller dispatch delay vs. carrier transit delay**, box volume, Boleto share, data-quality audit, and exact Kitagawa mix-shift (Region / State / Category + Strike / Correios / Black Friday window presets). |
| **Track 2** | `src/diagnostics/timeseries_forecast.py`, `app/tabs/tab_m2.py` | Sparse warm-up trimming, `ruptures` PELT structural change-points, STL seasonal anomaly detection, out-of-time holdout Ridge forecasting (with buyer/seller & 3-day rolling rain), plus exploratory OLS external + FRED macro driver summary. |
| **Track 3** | `data/generate_sample.py`, `src/stats_guardrails/guardrails.py`, `app/tabs/tab_m3.py` | Fixed-MDE power checks with **multi-MDE sensitivity (`+3pp` / `+5pp` / `+10pp`)**, BH-FDR vs. BY-FDR vs. Bonferroni across disjoint Region × Category slices, analytical Beta-Binomial Bayesian lift (`scipy`/`numpy`, no PyMC), known-ground-truth synthetic MAE proof, and cross-module BH-FDR backfill for M4. |
| **Track 4** | `docs/04_causal_dag.md`, `docs/assets/causal_dag_track4.png`, `src/causal_inference/causal_engine.py`, `app/tabs/tab_m4.py` | Approved visual **Domain Causal DAG** + column classification matrix, deterministic 1:1 PSM (incl. `distance_km` & `rolling_3day_rain_mm`) with overlap checks & pre/post SMD Love plot, May 2018 strike DiD (`m4_causal_did_strike`), ETA = 0 RDD (`±5/±7/±10d` bandwidth sensitivity + **Day +2 cliff** readout), and DoWhy Placebo + Random Common Cause refuters. |
| **Track 5** | `src/causal_ml/uplift_engine.py`, `app/tabs/tab_m5.py` | Honest out-of-sample `EconML` `CausalForestDML` on Olist, propensity overlap & stabilized IPW balance diagnostics, cumulative value gain curve, 5-policy comparison (incl. **Weather / Holiday Risk**), and **live interactive ROI sliders** (cost, efficiency, LTV multiplier, Top-K coverage). |
| **Track 6** | `src/common/schema.py`, `src/copilot/brief_generator.py`, `run_poc.py`, `app/main.py`, `app/tabs/tab_m6.py` | Strict 11-key Pydantic schema with finite-float checks, **`Approved` / `Needs Review` / `Diagnostic`** gate badges, citation grounding verifier, **Option 2 live Streamlit uploader & runner** (upload Olist ZIP or 9 CSVs, or run built-in synthetic demo via button click), and offline / Gemini / OpenAI Executive Brief export. |

---

## Quick Start (Local)

> Requires **Python 3.12** (tested conflict-free with `dowhy==0.12`, `econml==0.17.1`, `scikit-learn`, `ruptures`, `duckdb`, and `streamlit`).

```bash
# 1. Clone and enter the repository
git clone https://github.com/MysticMak100/talentsprint-capstone-mystic.git
cd talentsprint-capstone-mystic

# 2. Create a clean virtual environment & install verified pinned dependencies
python3.12 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Launch the interactive workbench (upload Olist ZIP/CSVs or run demo right in the sidebar!)
streamlit run app/main.py
```

Or run the entire pipeline from the terminal:
```bash
# Auto-uses real Olist CSVs if placed in data/raw/, else runs synthetic fallback
python run_poc.py                  # Add `--skip-api` to use the committed 27-state Parquet cache
python run_poc.py --synthetic      # Force synthetic Olist generator

# Run the automated verification suite (16 tests)
pytest -v
```

### Using the Real Kaggle Olist Dataset
1. **1-click inside Streamlit (easiest):** Keep **Preloaded Real Olist (95,824 orders)** selected and click **▶ Run Full Analysis (M1 → M6)** — the app automatically downloads the read-only `olist_brazilian_ecommerce.zip` (~44 MB) attached to the repository's `data-v1` GitHub Release (or your custom `OLIST_DATA_URL` secret/env var).
2. **Manual upload / local run:** Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (9 CSVs, ~44 MB zipped / ~121 MB unzipped), and either upload `archive.zip` (or the 9 CSVs) in the Streamlit sidebar or unzip them into `data/raw/` and run `python run_poc.py`.
3. Never commit `.csv`, `.zip`, `.duckdb`, or `.env` files to Git (`.gitignore` excludes them automatically).
4. **Attribution:** *Brazilian E-Commerce Public Dataset by Olist* (Olist & André Sionek, 2018), licensed under **CC BY-NC-SA 4.0** (non-commercial educational use).

---

## Hosting Live Online
See **[DEPLOY.md](DEPLOY.md)** for step-by-step instructions to get a free, shareable `https://...` link using:
- **Hugging Face Spaces (Recommended for live 95k-order uploads — free 16 GB RAM)**
- **Streamlit Community Cloud (`share.streamlit.io` — free 2-minute GitHub deploy)**

---

## Team Knowledge Transfer (KT) Session Guide (90 Minutes)
1. **00–10 min — Shared Spine Walkthrough:** Review `data/causalpulse.duckdb`, the 4 SQL marts, the 11-key `outputs/findings.json` contract, and the live upload-and-run UI.
2. **10–70 min — Six 10-Minute Module Walkthroughs (Same Format for Every Track):**
   - *2 min:* Business question & why naive analytics misleads.
   - *4 min:* Live code walkthrough (DuckDB mart → core algorithm → JSON finding → Streamlit tab).
   - *2 min:* Assumptions & guardrails (power/FDR, DAG colliders, overlap/IPW, citation grounding).
   - *2 min:* Next-iteration stretch goals.
3. **70–85 min — End-to-End Live Demo:** Upload the Olist ZIP in the sidebar → click **Run Full Analysis (M1 → M6)** → walk all 6 tabs & adjust ROI sliders.
4. **85–90 min — Peer Review & Shared Repo Sync:** Confirm branch ownership (`track-1-data` … `track-6-app`) before syncing to the shared team repository.
