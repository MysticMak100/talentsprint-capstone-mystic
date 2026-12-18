"""Tab 6: M6 Citation-Grounded Executive Brief, Approval Audit & findings.json Explorer (Track 6)."""

from __future__ import annotations

import json
from typing import List

import pandas as pd
import streamlit as st

from src.common.config import BRIEF_PATH, BRIEF_SIMPLE_PATH, FINDINGS_PATH
from src.common.schema import FindingRecord, classify_finding_status
from src.copilot.brief_generator import generate_executive_brief, render_plain_english_brief


def _get_secret_key(provider: str) -> str | None:
    name = "GEMINI_API_KEY" if provider == "gemini" else ("OPENAI_API_KEY" if provider == "openai" else "")
    if not name:
        return None
    try:
        val = st.secrets.get(name, None)
        return str(val).strip() if val else None
    except Exception:
        return None


def _escape_currency_md(text: str) -> str:
    return text.replace("R$", "R\\$")


def render(
    findings: List[FindingRecord],
    brief_md: str,
    details: dict,
    brief_simple_md: str = "",
) -> None:
    st.subheader("M6: Citation-Grounded Executive Decision Brief & Schema Audit")
    st.caption(
        "In plain English: Checks that every finding passed quality gates and writes a ready-to-share summary "
        "using only verified numbers — available in both Plain-English and Technical styles."
    )

    if not brief_simple_md:
        brief_simple_md = (
            BRIEF_SIMPLE_PATH.read_text(encoding="utf-8")
            if BRIEF_SIMPLE_PATH.exists()
            else render_plain_english_brief(findings)
        )

    audit = details.get("grounding_audit", {})
    m1, m2, m3 = st.columns(3)
    m1.metric("Active Copilot Mode", f"{details.get('mode_used', 'offline_deterministic')}")
    m2.metric("Modules Cited", f"{audit.get('n_modules_cited', len(findings))} / {len(findings)}")
    m3.metric("Citation Grounding Check", "PASS" if audit.get("all_citations_valid", True) else "CHECK")

    # Schema & Approval Gate Audit Table (Track 6 upgrade)
    st.markdown("#### Shared 11-Key Contract & Approval Gate Audit")
    audit_rows = []
    for f in findings:
        badge = classify_finding_status(f)
        icon = "✅ " if badge == "Approved" else ("⚠️ " if badge == "Needs Review" else "ℹ️ ")
        audit_rows.append(
            {
                "Module": f.module,
                "Status": f"{icon}{badge}",
                "Naive": f.naive_estimate,
                "Causal": f.causal_estimate,
                "p_value": f.statistical_guardrail.p_value,
                "fdr_q": f.statistical_guardrail.fdr_adjusted_q,
                "P(lift>0)": f.statistical_guardrail.bayesian_prob_positive,
                "Max SMD": f.refutation_checks.covariate_balance_max_smd,
                "Placebo OK": f.refutation_checks.placebo_treatment_passed,
            }
        )
    st.dataframe(pd.DataFrame(audit_rows), width="stretch")

    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.caption(
            "Records pass **Approved** only when refutation checks succeed, max SMD ≤ 0.10, and FDR q < 0.05 (when tested). "
            "Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` (or Streamlit/HF Secrets) to switch to a live LLM."
        )
        brief_style = st.radio(
            "Brief Style",
            ["Plain-English Summary", "Technical Cited Brief"],
            index=0,
            horizontal=True,
            key="m6_brief_style",
        )
    with col_b:
        provider_choice = st.selectbox("Brief Generator Mode", ["offline", "gemini", "openai"], index=0, key="m6_provider")
        if st.button("Regenerate Briefs", width="stretch"):
            new_md, mode = generate_executive_brief(
                FINDINGS_PATH,
                BRIEF_PATH,
                provider_override=provider_choice,
                api_key_override=_get_secret_key(provider_choice),
                tone="both",
                simple_output_path=BRIEF_SIMPLE_PATH,
            )
            st.success(f"Regenerated both briefs using `{mode}`")
            brief_md = new_md
            if BRIEF_SIMPLE_PATH.exists():
                brief_simple_md = BRIEF_SIMPLE_PATH.read_text(encoding="utf-8")

    st.markdown("---")
    if brief_style == "Plain-English Summary":
        st.markdown(_escape_currency_md(brief_simple_md))
    else:
        st.markdown(_escape_currency_md(brief_md))

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Download Plain-English (.md)",
            data=brief_simple_md,
            file_name="executive_brief_simple.md",
            mime="text/markdown",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Download Technical Brief (.md)",
            data=brief_md,
            file_name="executive_brief.md",
            mime="text/markdown",
            width="stretch",
        )
    with dl3:
        st.download_button(
            "Download findings.json",
            data=json.dumps([f.model_dump(mode="json") for f in findings], indent=2),
            file_name="findings.json",
            mime="application/json",
            width="stretch",
        )

    with st.expander("Inspect Raw Schema-Validated `outputs/findings.json` (11-Key Shared Contract)"):
        st.json([f.model_dump(mode="json") for f in findings])
