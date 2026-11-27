"""Shared JSON output contract validated across all 6 CausalPulse modules.

Every analytical module (M1-M5) emits records matching `FindingRecord` into
`outputs/findings.json` so M6 (Grounded Copilot & Streamlit UI) can render
charts, badges, and citation-grounded briefs without tight code coupling.
"""

from __future__ import annotations

import json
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

    @field_validator("ci_95")
    @classmethod
    def check_ci_order(cls, v: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if v is not None and v[0] > v[1]:
            raise ValueError(f"ci_95 lower bound ({v[0]}) cannot exceed upper bound ({v[1]}).")
        return v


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
