"""Tab 6: M6 Citation-Grounded Executive Brief & Shared findings.json Explorer (Track 6)."""

from __future__ import annotations

import json
from typing import List

import streamlit as st

from src.common.config import BRIEF_PATH, FINDINGS_PATH
from src.common.schema import FindingRecord
from src.copilot.brief_generator import generate_executive_brief


def render(findings: List[FindingRecord], brief_md: str, details: dict) -> None:
    st.subheader("M6: Citation-Grounded Executive Decision Brief & Verified JSON Contract")
    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.caption(
            f"Active mode: `{details.get('mode_used', 'offline_deterministic')}` | "
            f"Verified records cited: **{len(findings)}** | "
            "Configure `LLM_PROVIDER=gemini` or `openai` in `.env` to switch providers."
        )
    with col_b:
        provider_choice = st.selectbox("Brief Generator Mode", ["offline", "gemini", "openai"], index=0)
        if st.button("Regenerate Brief"):
            new_md, mode = generate_executive_brief(FINDINGS_PATH, BRIEF_PATH, provider_override=provider_choice)
            st.success(f"Regenerated using `{mode}`")
            brief_md = new_md

    st.markdown("---")
    st.markdown(brief_md)

    with st.expander("Inspect Raw Schema-Validated `outputs/findings.json` (11-Key Shared Contract)"):
        st.json([f.model_dump(mode="json") for f in findings])
        st.download_button(
            "Download findings.json",
            data=json.dumps([f.model_dump(mode="json") for f in findings], indent=2),
            file_name="findings.json",
            mime="application/json",
        )
