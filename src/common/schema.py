"""Shared JSON output contract validated across all 6 CausalPulse modules.

Every analytical module (M1-M5) emits records matching `FindingRecord` into
`outputs/findings.json` so M6 (Grounded Copilot & Streamlit UI) can render
charts, badges, and citation-grounded briefs without tight code coupling.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StatisticalGuardrail(BaseModel):
    """Frequentist, FDR, and analytical Bayesian statistical checks."""

    model_config = ConfigDict(extra="forbid")

    p_value: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    fdr_adjusted_q: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    bayesian_prob_positive: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class RefutationChecks(BaseModel):
    """Causal identification, covariate balance, and DoWhy refutation checks."""

    model_config = ConfigDict(extra="forbid")

    placebo_treatment_passed: Optional[bool] = None
    random_common_cause_passed: Optional[bool] = None
    covariate_balance_max_smd: Optional[float] = Field(default=None, ge=0.0)


class FindingRecord(BaseModel):
    """Canonical 11-key record shared across M1-M6 (`outputs/findings.json`)."""

    model_config = ConfigDict(extra="forbid")

    module: str = Field(..., min_length=2)
    business_question: str = Field(..., min_length=5)
    method: str = Field(..., min_length=2)
    segment: str = Field(..., min_length=2)
    external_context_controlled: List[str] = Field(default_factory=list)
    naive_estimate: Optional[float] = None
    causal_estimate: Optional[float] = None
    ci_95: Optional[Tuple[float, float]] = None
    statistical_guardrail: StatisticalGuardrail = Field(default_factory=StatisticalGuardrail)
    refutation_checks: RefutationChecks = Field(default_factory=RefutationChecks)
    business_takeaway: str = Field(..., min_length=10)

    @field_validator("naive_estimate", "causal_estimate")
    @classmethod
    def check_finite_estimate(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not math.isfinite(v):
            raise ValueError(f"Estimate must be finite, got {v}.")
        return v

    @field_validator("ci_95")
    @classmethod
    def check_ci_order(cls, v: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if v is not None:
            if not (math.isfinite(v[0]) and math.isfinite(v[1])):
                raise ValueError(f"ci_95 bounds must be finite, got {v}.")
            if v[0] > v[1]:
                raise ValueError(f"ci_95 lower bound ({v[0]}) cannot exceed upper bound ({v[1]}).")
        return v


def classify_finding_status(rec: FindingRecord) -> str:
    """Return Track 6 approval badge: 'Approved', 'Needs Review', or 'Diagnostic / Benchmark'."""
    g = rec.statistical_guardrail
    r = rec.refutation_checks
    has_ref = any(
        x is not None
        for x in (r.placebo_treatment_passed, r.random_common_cause_passed, r.covariate_balance_max_smd)
    )
    has_stats = any(x is not None for x in (g.p_value, g.fdr_adjusted_q, g.bayesian_prob_positive))

    if not has_ref and not has_stats:
        return "Diagnostic / Benchmark"

    if has_ref:
        ref_ok = (r.placebo_treatment_passed is not False) and (r.random_common_cause_passed is not False)
        smd_ok = r.covariate_balance_max_smd is None or r.covariate_balance_max_smd <= 0.10
        sig_ok = (
            (g.fdr_adjusted_q < 0.05)
            if g.fdr_adjusted_q is not None
            else (g.p_value < 0.05 if g.p_value is not None else True)
        )
        return "Approved" if (ref_ok and smd_ok and sig_ok) else "Needs Review"

    # Statistical-only / uplift findings (M3 FDR, M5 CATE)
    if g.fdr_adjusted_q is not None and g.fdr_adjusted_q >= 0.05:
        return "Needs Review"
    if g.p_value is not None and g.p_value >= 0.05:
        return "Needs Review"
    if g.bayesian_prob_positive is not None and g.bayesian_prob_positive < 0.90:
        return "Needs Review"
    return "Approved"


def validate_findings(records: List[dict | FindingRecord]) -> List[FindingRecord]:
    """Validate a list of raw dicts or FindingRecord instances."""
    validated: List[FindingRecord] = []
    for rec in records:
        if isinstance(rec, FindingRecord):
            validated.append(rec)
        else:
            validated.append(FindingRecord.model_validate(rec))
    return validated


def save_findings(records: List[dict | FindingRecord], path: Path) -> List[FindingRecord]:
    """Validate and write canonical findings JSON to disk."""
    validated = validate_findings(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [r.model_dump(mode="json") for r in validated]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return validated


def load_findings(path: Path) -> List[FindingRecord]:
    """Load and schema-validate findings JSON from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("findings.json must contain a top-level JSON array of FindingRecord objects.")
    return validate_findings(raw)
