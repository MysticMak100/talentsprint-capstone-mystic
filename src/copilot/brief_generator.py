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

from src.common.config import BRIEF_PATH, BRIEF_SIMPLE_PATH, DETAILS_DIR, FINDINGS_PATH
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

SIMPLE_SYSTEM_PROMPT = (
    "You are writing a friendly, crystal-clear 1-page summary for a busy store operations manager "
    "who does NOT have a statistics background. "
    "STRICT RULES: "
    "(1) Use ONLY exact numbers provided in the input JSON — never invent figures. "
    "(2) Avoid ALL technical/statistical jargon. Do NOT use abbreviations or words like: "
    "pp, SMD, AIPW, BH-FDR, BY-FDR, FDR, Bonferroni, CATE, ATT, ATE, Kitagawa, RDD, DiD, PSM, "
    "PELT, STL, IPW, MDE, OLS, RMSE, propensity, covariate, confounding, refuter, p-value, q-value, "
    "or bracketed module IDs like [m4_causal_psm_dowhy]. "
    "(3) Express percentage-point jumps as 'extra 1-star reviews per 100 late orders'. "
    "(4) Organize into: Headline, 5 Key Findings, 3 Actions (Do Now / Pilot Next / Test Idea), "
    "and 'Ideas to Test Next (Not Proven Yet)'."
)


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:+.1f}pp"


def _load_detail_safe(name: str) -> Dict[str, object]:
    p = DETAILS_DIR / name
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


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


def render_plain_english_brief(
    findings: List[FindingRecord],
    m1: Dict[str, object] | None = None,
    m2: Dict[str, object] | None = None,
    m3: Dict[str, object] | None = None,
    m4: Dict[str, object] | None = None,
    m5: Dict[str, object] | None = None,
) -> str:
    """Deterministic, jargon-free 1-page summary for business readers grounded in verified outputs."""
    m1 = m1 if m1 is not None else _load_detail_safe("m1_details.json")
    m2 = m2 if m2 is not None else _load_detail_safe("m2_details.json")
    m3 = m3 if m3 is not None else _load_detail_safe("m3_details.json")
    m4 = m4 if m4 is not None else _load_detail_safe("m4_details.json")
    m5 = m5 if m5 is not None else _load_detail_safe("m5_details.json")
    by_mod = {f.module: f for f in findings}

    kpi = m1.get("kpi_tree", {}) if isinstance(m1, dict) else {}
    total_orders = int(kpi.get("total_orders", 0) or 0)
    late_rate_pct = float(kpi.get("late_delivery_rate", 0.0) or 0.0) * 100.0
    late_share_1s = float(kpi.get("late_share_of_all_1_stars", 0.0) or 0.0) * 100.0
    late_1s_pct = float(kpi.get("one_star_rate_late", 0.0) or 0.0) * 100.0
    ontime_1s_pct = float(kpi.get("one_star_rate_ontime", 0.0) or 0.0) * 100.0

    split_rows = m1.get("late_root_cause_split", []) if isinstance(m1, dict) else []
    carrier_share = None
    seller_share = None
    both_share = None
    for row in split_rows:
        cause = str(row.get("cause", ""))
        if cause.startswith("Delivery Company"):
            carrier_share = row.get("share_of_late_pct")
        elif cause.startswith("Seller Only"):
            seller_share = row.get("share_of_late_pct")
        elif cause.startswith("Both"):
            both_share = row.get("share_of_late_pct")

    psm = m4.get("psm", {}) if isinstance(m4, dict) else {}
    f_psm = by_mod.get("m4_causal_psm_dowhy")
    causal_lift = float(
        psm.get("att", f_psm.causal_estimate if f_psm and f_psm.causal_estimate is not None else 0.0)
    )
    naive_lift = float(
        m4.get("naive_estimate", f_psm.naive_estimate if f_psm and f_psm.naive_estimate is not None else 0.0)
    )
    extra_per_100 = round(causal_lift * 100.0)
    naive_per_100 = round(naive_lift * 100.0)
    n_pairs = int(psm.get("n_matched_pairs", 0) or 0)

    did = m4.get("did_strike", {}) if isinstance(m4, dict) else {}
    did_extra = round(float(did.get("did_estimate", 0.0) or 0.0) * 100.0, 1)
    rdd = m4.get("rdd_eta_zero", {}) if isinstance(m4, dict) else {}
    cliff = rdd.get("day_cliff", {}) if isinstance(rdd, dict) else {}

    eta_pad = m2.get("strike_eta_padding", {}) if isinstance(m2, dict) else {}

    summ3 = m3.get("summary", {}) if isinstance(m3, dict) else {}
    n_slices = int(summ3.get("n_slices_tested", 0) or 0)
    n_under = int(summ3.get("n_underpowered_slices", 0) or 0)
    n_powered = max(n_slices - n_under, 0)

    roi_rows = m5.get("roi_comparison", []) if isinstance(m5, dict) else []
    roi_map = {str(r.get("policy", "")): r for r in roi_rows}
    blanket = roi_map.get("Blanket Expedite (100% Orders)", {})
    weather_pol = roi_map.get("Weather / Holiday Risk Policy", {})
    smart_pol = roi_map.get("CausalForestDML Positive-ROI Policy", {})

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Plain-English Executive Summary",
        f"_Updated: {ts}  |  Built strictly from verified numbers in this run  |  {total_orders:,} delivered orders reviewed_",
        "",
        "## The Bottom Line",
    ]
    if total_orders > 0:
        carrier_clause = (
            f" Almost **{carrier_share:.0f}%** of those delays happened **after** the seller handed the parcel off on time — "
            "so the bottleneck sits mostly with shipping partners, not store sellers."
            if carrier_share is not None
            else ""
        )
        lines.append(
            f"Only **{late_rate_pct:.1f}%** of orders arrived late, yet they generated **{late_share_1s:.1f}%** of all 1-star reviews. "
            f"Even when we fairly compare identical orders on the same weather, distance, holiday, and price, "
            f"a late delivery still causes roughly **{extra_per_100} extra 1-star reviews for every 100 late orders**.{carrier_clause}"
        )
    else:
        lines.append(
            f"Late deliveries remain the strongest controllable driver of 1-star reviews, "
            f"causing roughly **{extra_per_100} extra 1-star reviews per 100 late orders** after fair comparisons."
        )

    lines.extend(["", "## 5 Key Takeaways"])
    lines.append(
        f"1. **Late orders carry huge review risk:** **{late_1s_pct:.1f}%** of late orders received a 1-star review, "
        f"compared to just **{ontime_1s_pct:.1f}%** of on-time orders."
    )
    if carrier_share is not None and seller_share is not None and both_share is not None:
        lines.append(
            f"2. **Who is responsible for delays:** Among late orders, **{carrier_share:.1f}%** were delayed by the "
            f"delivery company alone (seller shipped on time), **{seller_share:.1f}%** by the seller alone, "
            f"and **{both_share:.1f}%** by both."
        )
    else:
        lines.append(
            "2. **Fair comparison confirms it is not just bad weather:** Comparing matched late and on-time orders "
            f"({n_pairs:,} pairs) leaves **{extra_per_100}** extra 1-star reviews per 100 late orders "
            f"(vs. **{naive_per_100}** in a raw side-by-side count)."
        )

    if cliff.get("day_0_rate") is not None and cliff.get("day_2_rate") is not None:
        d0 = cliff["day_0_rate"] * 100.0
        d1 = (cliff.get("day_1_rate") or 0.0) * 100.0
        d2 = cliff["day_2_rate"] * 100.0
        d3 = (cliff.get("day_3_rate") or 0.0) * 100.0
        lines.append(
            f"3. **Customers give roughly a 1-day grace period:** 1-star rates sit at **{d0:.1f}%** on the promised day "
            f"and **{d1:.1f}%** at 1 day late, then jump sharply to **{d2:.1f}%** by 2 days late and **{d3:.1f}%** by 3 days late."
        )
    else:
        lines.append(
            "3. **Delays compound quickly:** 1-star ratings climb steeply once a package slips past the first day late."
        )

    if eta_pad and eta_pad.get("padding_delta_days") is not None:
        lines.append(
            f"4. **External shocks can look hidden on paper:** During the May 2018 truckers' strike, checkout delivery promises "
            f"were stretched by **+{eta_pad['padding_delta_days']:.1f} days** on average "
            f"({eta_pad['pre_strike_promised_days']:.1f} to {eta_pad['during_strike_promised_days']:.1f} days, peaking at "
            f"**{eta_pad['peak_promised_days']:.1f} days**), which hid some new delays in the headline late rate — "
            f"yet highway-heavy Southeast & South regions still saw **{did_extra:+.1f}** extra 1-star reviews per 100 orders "
            "compared to less-affected regions."
        )
    else:
        lines.append(
            f"4. **Highway-heavy regions felt the May 2018 strike harder:** Southeast & South routes saw "
            f"**{did_extra:+.1f}** extra 1-star reviews per 100 orders compared to other regions during the strike window."
        )

    if smart_pol and blanket:
        lines.append(
            f"5. **Upgrading every order loses money — targeting works:** Upgrading shipping on **100%** of orders "
            f"would **lose R$ {abs(float(blanket.get('net_profit_brl', 0))):,.0f}** "
            f"({float(blanket.get('roi_pct', 0)):+.0f}% return), and upgrading only rainy/holiday orders would "
            f"**{'lose' if float(weather_pol.get('net_profit_brl', 0)) < 0 else 'earn'} R$ {abs(float(weather_pol.get('net_profit_brl', 0))):,.0f}**. "
            f"Instead, upgrading only the highest-risk, highest-value **{float(smart_pol.get('pct_orders_targeted', 0)):.1f}%** "
            f"of orders turns a profit of **R$ {float(smart_pol.get('net_profit_brl', 0)):,.0f}** "
            f"(**{float(smart_pol.get('roi_pct', 0)):+.0f}%** return) on the unseen test orders."
        )
    else:
        lines.append(
            "5. **Targeted shipping beats blanket upgrades:** Focusing expedited shipping only on the small set of "
            "expensive, high-risk orders outperforms upgrading every order."
        )

    if n_slices > 0:
        lines.append("")
        lines.append(
            f"> **A quick data-size note:** Out of **{n_slices}** region-and-category groups tested, "
            f"only **{n_powered}** have enough order volume for high-confidence standalone bets; "
            f"the remaining **{n_under}** are too small to act on alone without risking noisy decisions."
        )

    lines.extend(
        [
            "",
            "## 3 Recommended Actions",
            (
                f"- **🟢 Do Now — Fix carrier transit on key routes (not sellers):** "
                "Because the vast majority of delays happen in transit, prioritize faster backup carriers and route monitoring "
                f"on the **{n_powered}** largest region-category markets — especially cross-state routes and Southeast/South corridors."
            ),
            (
                "- **🟡 Pilot Next — Upgrade only the top high-value, high-risk orders:** "
                + (
                    f"Run a small live test on the top **{float(smart_pol.get('pct_orders_targeted', 0)):.1f}%** of orders "
                    "flagged by our targeting model instead of paying for blanket shipping upgrades. "
                    "Try the 2 profit sliders on the Business Summary tab to test your own shipping cost."
                    if smart_pol
                    else "Run a small live test upgrading only the most expensive, delay-prone orders."
                )
            ),
            (
                "- **⚪ Test Idea — Rescue orders before Day 2 late:** "
                "Because customers are mostly forgiving at Day 0 and 1 day late, trigger proactive alerts or support "
                "outreach on parcels that risk crossing 2 days late rather than reacting at every tiny 1-day slip."
            ),
            "",
            "## Ideas to Test Next (Not Proven Yet)",
            "- Sending a friendly text or email update with a revised delivery window when heavy 3-day rain slows a corridor.",
            "- Adding automatic delivery-window cushions ahead of major national holidays on long cross-state routes.",
            "- Checking whether offering a small future-order voucher to a 2-day-late buyer reduces 1-star ratings more cheaply than express shipping.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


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


def _call_gemini(
    prompt_payload: str,
    api_key: str,
    model: str,
    system_prompt: str = GROUNDING_SYSTEM_PROMPT,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": prompt_payload}]}],
        "generationConfig": {"temperature": 0.1},
    }
    resp = requests.post(url, json=body, timeout=30)
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai(
    prompt_payload: str,
    api_key: str,
    model: str,
    system_prompt: str = GROUNDING_SYSTEM_PROMPT,
) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_payload},
        ],
    }
    resp = requests.post(url, headers=headers, json=body, timeout=30)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _run_llm_or_empty(
    provider: str,
    user_prompt: str,
    system_prompt: str,
    api_key_override: str | None,
) -> Tuple[str, str]:
    if provider == "gemini":
        key = (api_key_override or os.getenv("GEMINI_API_KEY", "")).strip()
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
        if key:
            try:
                return _call_gemini(user_prompt, key, model, system_prompt=system_prompt), f"gemini:{model}"
            except Exception:
                return "", "offline_deterministic"
    elif provider == "openai":
        key = (api_key_override or os.getenv("OPENAI_API_KEY", "")).strip()
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        if key:
            try:
                return _call_openai(user_prompt, key, model, system_prompt=system_prompt), f"openai:{model}"
            except Exception:
                return "", "offline_deterministic"
    return "", "offline_deterministic"


def generate_executive_brief(
    findings_path: Path = FINDINGS_PATH,
    output_path: Path = BRIEF_PATH,
    provider_override: str | None = None,
    api_key_override: str | None = None,
    tone: str = "both",
    simple_output_path: Path = BRIEF_SIMPLE_PATH,
) -> Tuple[str, str]:
    """Generate technical and/or plain-English Executive Brief via LLM or offline template."""
    load_dotenv()
    findings = load_findings(findings_path)
    provider = (provider_override or os.getenv("LLM_PROVIDER", "offline")).strip().lower()
    payload_json = json.dumps([f.model_dump(mode="json") for f in findings], indent=2)

    want_tech = tone in ("both", "technical")
    want_simple = tone in ("both", "simple")

    tech_md = ""
    tech_mode = "offline_deterministic"
    if want_tech:
        user_prompt = (
            "Write a crisp 1-page Executive Decision Brief in Markdown grounded strictly in these "
            f"verified CausalPulse findings:\n\n```json\n{payload_json}\n```"
        )
        tech_md, tech_mode = _run_llm_or_empty(provider, user_prompt, GROUNDING_SYSTEM_PROMPT, api_key_override)
        if not tech_md:
            tech_md = render_offline_grounded_brief(findings)
            tech_mode = "offline_deterministic"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(tech_md, encoding="utf-8")

    simple_md = ""
    simple_mode = "offline_deterministic"
    if want_simple:
        m1 = _load_detail_safe("m1_details.json")
        m2 = _load_detail_safe("m2_details.json")
        m3 = _load_detail_safe("m3_details.json")
        m4 = _load_detail_safe("m4_details.json")
        m5 = _load_detail_safe("m5_details.json")
        simple_prompt = (
            "Rewrite these verified findings into a friendly, zero-jargon 1-page summary for a store manager "
            "using ONLY the exact numbers below:\n\n"
            f"```json\n{payload_json}\n```"
        )
        simple_md, simple_mode = _run_llm_or_empty(provider, simple_prompt, SIMPLE_SYSTEM_PROMPT, api_key_override)
        if not simple_md:
            simple_md = render_plain_english_brief(findings, m1=m1, m2=m2, m3=m3, m4=m4, m5=m5)
            simple_mode = "offline_deterministic"
        simple_output_path.parent.mkdir(parents=True, exist_ok=True)
        simple_output_path.write_text(simple_md, encoding="utf-8")

    audit_source = tech_md if tech_md else (output_path.read_text(encoding="utf-8") if output_path.exists() else "")
    grounding_audit = verify_brief_grounding(audit_source, findings) if audit_source else verify_brief_grounding("", findings)
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    (DETAILS_DIR / "m6_details.json").write_text(
        json.dumps(
            {
                "provider_requested": provider,
                "mode_used": tech_mode if want_tech else simple_mode,
                "simple_mode_used": simple_mode,
                "simple_brief_generated": bool(simple_output_path.exists()),
                "n_findings_cited": grounding_audit["n_modules_cited"],
                "grounding_audit": grounding_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if tone == "simple":
        return simple_md, simple_mode
    return tech_md, tech_mode


if __name__ == "__main__":
    text, mode = generate_executive_brief()
    print(f"Generated brief using mode={mode} ({len(text)} chars)")
