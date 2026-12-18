"""M6: Citation-Grounded Executive Brief Generator (Provider-Agnostic LLM Adapter + Offline Template).

Owner: Track 6 (Grounded AI Copilot, Streamlit Workbench & Pipeline Integration)

Reads ONLY schema-validated findings from `outputs/findings.json` and generates a concise,
100% citation-grounded 1-page Executive Decision Brief (`outputs/executive_brief.md`).

Zero-config & portability guarantee:
  - Reads `LLM_PROVIDER`, `GEMINI_API_KEY`, `OPENAI_API_KEY` from `.env` (if present).
  - Defaults cleanly to `offline`: a deterministic grounded template citing exact verified
    numbers and module IDs from `outputs/findings.json` with zero hallucinations and zero API keys.
  - When `LLM_PROVIDER=gemini` or `openai` with a valid key, calls the provider's REST endpoint
    with a strict grounding system prompt and automatically falls back to offline mode on errors.

TODO(full-solution — Track 6):
  - Add automated post-generation numeric citation verifier asserting every number in the LLM
    response matches a field in `outputs/findings.json` within tolerance.
  - Add interactive Q&A hypothesis brainstorming mode tagging untested ideas as `Candidate Hypothesis`.
  - Optionally wrap `run_poc.py` + `outputs/findings.json` behind a thin FastAPI + React UI in Week 4.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from dotenv import load_dotenv

from src.common.config import BRIEF_PATH, DETAILS_DIR, FINDINGS_PATH
from src.common.schema import FindingRecord, classify_finding_status, load_findings

GROUNDING_SYSTEM_PROMPT = (
    "You are CausalPulse Copilot, an executive decision intelligence narrator. "
    "STRICT GROUNDING RULES: "
    "(1) Cite ONLY exact numbers present in the provided verified `findings.json` array. "
    "(2) Attach inline module citations like [m4_causal_psm_dowhy] after every numeric claim. "
    "(3) Highlight explicitly where naive correlation overstated internal blame vs. context-adjusted causal AI. "
    "(4) Label any follow-up ideas not tested in `findings.json` under a separate 'Candidate Hypotheses (Untested)' section. "
    "(5) Never invent statistics, dollar figures, or p-values."
)


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:+.1f}pp"


def verify_brief_grounding(brief_md: str, findings: List[FindingRecord]) -> Dict[str, object]:
    """Verify every cited `[module_id]` in the brief exists in validated `findings.json`."""
    valid_modules = {f.module for f in findings}
    cited_raw = re.findall(r"\[([a-z0-9_]+)\]", brief_md)
    cited_modules = [c for c in cited_raw if c.startswith("m") and "_" in c]
    unknown = sorted(set(cited_modules) - valid_modules)
    covered = sorted(set(cited_modules) & valid_modules)
    return {
        "n_findings_total": len(findings),
        "n_modules_cited": len(covered),
        "cited_modules": covered,
        "unknown_citations": unknown,
        "has_candidate_hypothesis_section": "Candidate Hypothesis" in brief_md or "Candidate Hypotheses" in brief_md,
        "all_citations_valid": len(unknown) == 0 and len(covered) > 0,
    }


def render_offline_grounded_brief(findings: List[FindingRecord]) -> str:
    """Deterministic, 100% citation-grounded Executive Brief directly from verified JSON findings."""
    by_mod = {f.module: f for f in findings}
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    statuses = [classify_finding_status(f) for f in findings]
    n_approved = sum(1 for s in statuses if s == "Approved")
    n_review = sum(1 for s in statuses if s == "Needs Review")

    lines = [
        "# CausalPulse Executive Decision Brief",
        (
            f"_Generated: {ts}  |  Mode: Deterministic Offline Grounded Template  |  "
            f"Verified Findings: {len(findings)} ({n_approved} Approved, {n_review} Needs Review)_"
        ),
        "",
        "## 1. Executive Headline: Correlation vs. Causation",
    ]

    if "m4_causal_psm_dowhy" in by_mod:
        f4 = by_mod["m4_causal_psm_dowhy"]
        ci_txt = f"[{f4.ci_95[0]*100:+.1f}pp, {f4.ci_95[1]*100:+.1f}pp]" if f4.ci_95 else "N/A"
        badge = classify_finding_status(f4)
        lines.append(
            f"- **Core Causal Finding (`[{f4.module}]` — {badge}):** {f4.business_takeaway} "
            f"(Naive: `{_fmt_pct(f4.naive_estimate)}` vs. Causal PSM: `{_fmt_pct(f4.causal_estimate)}`, "
            f"95% CI `{ci_txt}`, max post-match SMD `{f4.refutation_checks.covariate_balance_max_smd}`, "
            f"DoWhy placebo passed: `{f4.refutation_checks.placebo_treatment_passed}`)."
        )

    if "m3_synthetic_benchmark" in by_mod:
        f3b = by_mod["m3_synthetic_benchmark"]
        lines.append(
            f"- **Ground-Truth Estimator Proof (`[{f3b.module}]`):** {f3b.business_takeaway}"
        )

    lines.extend(["", "## 2. Verified Evidence Across All 5 Analytical Pillars"])
    for f in findings:
        ctx = ", ".join(f.external_context_controlled) if f.external_context_controlled else "none"
        badge = classify_finding_status(f)
        guard_parts = []
        if f.statistical_guardrail.p_value is not None:
            guard_parts.append(f"p={f.statistical_guardrail.p_value:.4g}")
        if f.statistical_guardrail.fdr_adjusted_q is not None:
            guard_parts.append(f"FDR q={f.statistical_guardrail.fdr_adjusted_q:.4g}")
        if f.statistical_guardrail.bayesian_prob_positive is not None:
            guard_parts.append(f"P(lift>0)={f.statistical_guardrail.bayesian_prob_positive*100:.1f}%")
        if f.refutation_checks.covariate_balance_max_smd is not None:
            guard_parts.append(f"max SMD={f.refutation_checks.covariate_balance_max_smd:.4f}")
        guard_str = " | ".join(guard_parts) if guard_parts else "Diagnostic / Benchmark"
        lines.append(f"### `[{f.module}]` — {f.method} — **`{badge}`**")
        lines.append(f"- **Segment:** {f.segment}")
        lines.append(f"- **Context Controlled:** `{ctx}`")
        lines.append(f"- **Guardrails:** {guard_str}")
        lines.append(f"- **Verified Takeaway:** {f.business_takeaway}")
        lines.append("")

    lines.extend(["## 3. Recommended Action Plan (ROI-Ranked)"])
    if "m5_causal_ml_uplift" in by_mod:
        f5 = by_mod["m5_causal_ml_uplift"]
        lines.append(f"1. **Prioritize High-CATE SLA Protection (`[{f5.module}]` — {classify_finding_status(f5)}):** {f5.business_takeaway}")
    if "m4_causal_rdd_did" in by_mod:
        f4r = by_mod["m4_causal_rdd_did"]
        lines.append(f"2. **Monitor the Promised ETA Boundary (`[{f4r.module}]` — {classify_finding_status(f4r)}):** {f4r.business_takeaway}")
    if "m4_causal_did_strike" in by_mod:
        f4d = by_mod["m4_causal_did_strike"]
        lines.append(f"3. **Hedge Corridor Shock Exposure (`[{f4d.module}]` — {classify_finding_status(f4d)}):** {f4d.business_takeaway}")
    if "m3_stats_guardrails_fdr" in by_mod:
        f3 = by_mod["m3_stats_guardrails_fdr"]
        lines.append(f"4. **Enforce FDR & Power Gates Before Escalating Alerts (`[{f3.module}]` — {classify_finding_status(f3)}):** {f3.business_takeaway}")

    lines.extend(
        [
            "",
            "## 4. Candidate Hypotheses (Untested — Requires Next-Sprint Verification)",
            "- _Candidate Hypothesis:_ Proactive SMS ETA updates during heavy rain alerts (`daily_precip_mm >= 15mm` or elevated 3-day rolling rain) may partially offset customer dissatisfaction even when carrier transit slows.",
            "- _Candidate Hypothesis:_ Rescuing at-risk packages before Day +2 late (rather than Day 0) may deliver higher marginal review savings on real Olist corridors.",
            "- _Candidate Hypothesis:_ Dynamic SLA buffer padding in `Southeast` & `South` corridors ahead of national holidays may shift orders just left of the `ETA = 0` boundary.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def _call_gemini(prompt_payload: str, api_key: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "system_instruction": {"parts": [{"text": GROUNDING_SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": prompt_payload}]}],
        "generationConfig": {"temperature": 0.1},
    }
    resp = requests.post(url, json=body, timeout=30)
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai(prompt_payload: str, api_key: str, model: str) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_payload},
        ],
    }
    resp = requests.post(url, headers=headers, json=body, timeout=30)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def generate_executive_brief(
    findings_path: Path = FINDINGS_PATH,
    output_path: Path = BRIEF_PATH,
    provider_override: str | None = None,
    api_key_override: str | None = None,
) -> Tuple[str, str]:
    """Generate citation-grounded Executive Brief via configured provider or offline fallback."""
    load_dotenv()
    findings = load_findings(findings_path)
    provider = (provider_override or os.getenv("LLM_PROVIDER", "offline")).strip().lower()
    payload_json = json.dumps([f.model_dump(mode="json") for f in findings], indent=2)
    user_prompt = (
        "Write a crisp 1-page Executive Decision Brief in Markdown grounded strictly in these "
        f"verified CausalPulse findings:\n\n```json\n{payload_json}\n```"
    )

    used_mode = "offline_deterministic"
    brief_md = ""

    if provider == "gemini":
        key = (api_key_override or os.getenv("GEMINI_API_KEY", "")).strip()
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
        if key:
            try:
                brief_md = _call_gemini(user_prompt, key, model)
                used_mode = f"gemini:{model}"
            except Exception:
                brief_md = ""
    elif provider == "openai":
        key = (api_key_override or os.getenv("OPENAI_API_KEY", "")).strip()
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        if key:
            try:
                brief_md = _call_openai(user_prompt, key, model)
                used_mode = f"openai:{model}"
            except Exception:
                brief_md = ""

    if not brief_md:
        brief_md = render_offline_grounded_brief(findings)
        used_mode = "offline_deterministic"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(brief_md, encoding="utf-8")

    grounding_audit = verify_brief_grounding(brief_md, findings)
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    (DETAILS_DIR / "m6_details.json").write_text(
        json.dumps(
            {
                "provider_requested": provider,
                "mode_used": used_mode,
                "n_findings_cited": grounding_audit["n_modules_cited"],
                "grounding_audit": grounding_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return brief_md, used_mode


if __name__ == "__main__":
    text, mode = generate_executive_brief()
    print(f"Generated brief using mode={mode} ({len(text)} chars)")
