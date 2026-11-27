# Track 6 Spec: Shared JSON Contract, Grounded Copilot & 6-Tab Streamlit UI

## 1. Shared 11-Key JSON Contract (`src/common/schema.py` -> `outputs/findings.json`)
Every record emitted by M1–M5 is validated strictly via Pydantic (`FindingRecord`):
- `module`, `business_question`, `method`, `segment`, `external_context_controlled`
- `naive_estimate`, `causal_estimate`, `ci_95`
- `statistical_guardrail` (`p_value`, `fdr_adjusted_q`, `bayesian_prob_positive`)
- `refutation_checks` (`placebo_treatment_passed`, `random_common_cause_passed`, `covariate_balance_max_smd`)
- `business_takeaway`

## 2. Grounding & Portability Rules (`src/copilot/brief_generator.py`)
- Defaults cleanly to `LLM_PROVIDER=offline` (deterministic grounded template citing exact `outputs/findings.json` metrics).
- Supports live `gemini` and `openai` providers via `.env` with automatic offline fallback.
- Untested follow-up ideas are explicitly isolated under **Candidate Hypotheses (Untested)**.

## 3. Full-Solution Expansion Checklist
- [ ] Add automated post-generation numeric citation checker verifying 100% traceability to `findings.json`.
- [ ] Deploy core 6-tab Streamlit app to Streamlit Community Cloud.
- [ ] Conditional Week 4 stretch: thin FastAPI + React/Next.js wrapper once Streamlit is 100% green.
