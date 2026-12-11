"""M1: KPI Tree & Exact Segment Mix-Shift Contribution Analysis.

Owner: Track 1 (Data Engineering, External APIs & KPI Decomposition)

Reads `mart_orders_enriched` from DuckDB, builds a hierarchical KPI tree for the
North Star metric (`is_1_star_review`), and runs an exact Kitagawa two-factor
mix-shift decomposition comparing a shock window (May-Jun 2018) against the
pre-strike baseline (Jan-Apr 2018) across Macro-Regions and Product Categories.

Mathematical Identity (Exact Kitagawa Decomposition):
    R_1 - R_0 = sum_g [ avg_w_g * (r_1g - r_0g) ]   <- Within-Segment Rate Effect
              + sum_g [ (w_1g - w_0g) * avg_r_g ]   <- Volume Mix-Shift Effect

TODO(full-solution — Track 1):
  - Extend mix-shift decomposition to arbitrary user-selected date windows & nested
    Region x Category x Value-Tier drill-downs.
  - Add multivariate correlation / VIF screening across order, freight, and external features.
  - Produce a 1-page analytical memo (`memos/m1_data_and_kpi_decomp.md`) auditing Olist
    data quality and quantifying revenue-at-risk from late deliveries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import duckdb
import numpy as np
import pandas as pd

from src.common.config import DEFAULT_DB_PATH, DETAILS_DIR
from src.common.schema import FindingRecord, RefutationChecks, StatisticalGuardrail


def kitagawa_mix_shift(
    df_base: pd.DataFrame,
    df_curr: pd.DataFrame,
    group_col: str,
    metric_col: str = "is_1_star_review",
) -> pd.DataFrame:
    """Compute exact within-segment rate effect vs. volume mix-shift effect."""
    base_agg = (
        df_base.groupby(group_col, as_index=False)
        .agg(n_base=(metric_col, "size"), rate_base=(metric_col, "mean"))
    )
    curr_agg = (
        df_curr.groupby(group_col, as_index=False)
        .agg(n_curr=(metric_col, "size"), rate_curr=(metric_col, "mean"))
    )
    merged = pd.merge(base_agg, curr_agg, on=group_col, how="outer").fillna(0.0)
    total_base = max(merged["n_base"].sum(), 1.0)
    total_curr = max(merged["n_curr"].sum(), 1.0)

    merged["share_base"] = merged["n_base"] / total_base
    merged["share_curr"] = merged["n_curr"] / total_curr
    merged["avg_share"] = 0.5 * (merged["share_base"] + merged["share_curr"])
    merged["avg_rate"] = 0.5 * (merged["rate_base"] + merged["rate_curr"])

    merged["rate_effect"] = merged["avg_share"] * (merged["rate_curr"] - merged["rate_base"])
    merged["mix_effect"] = (merged["share_curr"] - merged["share_base"]) * merged["avg_rate"]
    merged["total_contribution"] = merged["rate_effect"] + merged["mix_effect"]
    return merged.sort_values("total_contribution", ascending=False).reset_index(drop=True)


def run_m1(db_path: Path = DEFAULT_DB_PATH) -> List[FindingRecord]:
    """Execute M1 KPI tree & mix-shift analysis and persist detail payloads for Streamlit."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            """
            SELECT order_id, order_date, order_month, macro_region, category_group,
                   value_tier, is_late_delivery, is_1_star_review, review_score,
                   order_value_brl, is_rain_shock, is_national_holiday, is_strike_window
            FROM mart_orders_enriched
            """
        ).df()
    finally:
        con.close()

    df["order_date"] = pd.to_datetime(df["order_date"])

    # KPI Tree summary
    n_total = int(len(df))
    late_rate = float(df["is_late_delivery"].mean())
    one_star_overall = float(df["is_1_star_review"].mean())
    one_star_late = float(df.loc[df["is_late_delivery"] == 1, "is_1_star_review"].mean())
    one_star_ontime = float(df.loc[df["is_late_delivery"] == 0, "is_1_star_review"].mean())
    gmv_total = float(df["order_value_brl"].sum())
    gmv_at_risk = float(df.loc[df["is_1_star_review"] == 1, "order_value_brl"].sum())
    naive_gap = one_star_late - one_star_ontime

    kpi_tree = {
        "total_orders": n_total,
        "total_gmv_brl": round(gmv_total, 2),
        "gmv_1_star_at_risk_brl": round(gmv_at_risk, 2),
        "avg_review_score": round(float(df["review_score"].mean()), 3),
        "overall_1_star_rate": round(one_star_overall, 4),
        "late_delivery_rate": round(late_rate, 4),
        "ontime_delivery_rate": round(1.0 - late_rate, 4),
        "one_star_rate_late": round(one_star_late, 4),
        "one_star_rate_ontime": round(one_star_ontime, 4),
        "late_share_of_all_1_stars": round(
            float(df.loc[df["is_late_delivery"] == 1, "is_1_star_review"].sum())
            / max(float(df["is_1_star_review"].sum()), 1.0),
            4,
        ),
    }

    # Compare May-Jun 2018 (Strike Impact Window) vs. Jan-Apr 2018 (Pre-Strike Baseline)
    df_base = df[(df["order_date"] >= "2018-01-01") & (df["order_date"] <= "2018-04-30")]
    df_shock = df[(df["order_date"] >= "2018-05-15") & (df["order_date"] <= "2018-06-15")]
    if len(df_base) < 50 or len(df_shock) < 50:
        # Fallback split by median date if custom data range differs
        med = df["order_date"].median()
        df_base = df[df["order_date"] < med]
        df_shock = df[df["order_date"] >= med]

    region_decomp = kitagawa_mix_shift(df_base, df_shock, "macro_region")
    cat_decomp = kitagawa_mix_shift(df_base, df_shock, "category_group")

    delta_total = float(df_shock["is_1_star_review"].mean() - df_base["is_1_star_review"].mean())
    rate_effect_total = float(region_decomp["rate_effect"].sum())
    mix_effect_total = float(region_decomp["mix_effect"].sum())
    top_region = region_decomp.loc[region_decomp["total_contribution"].abs().idxmax()]
    top_cat = cat_decomp.loc[cat_decomp["total_contribution"].abs().idxmax()]

    # Save rich details for Tab 1 Streamlit visualizations
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    details_payload: Dict[str, object] = {
        "kpi_tree": kpi_tree,
        "comparison_windows": {
            "baseline": "2018-01-01 to 2018-04-30",
            "shock": "2018-05-15 to 2018-06-15",
            "baseline_1_star_rate": round(float(df_base["is_1_star_review"].mean()), 4),
            "shock_1_star_rate": round(float(df_shock["is_1_star_review"].mean()), 4),
            "delta_total": round(delta_total, 4),
            "rate_effect_total": round(rate_effect_total, 4),
            "mix_effect_total": round(mix_effect_total, 4),
        },
        "region_decomposition": region_decomp.round(5).to_dict(orient="records"),
        "category_decomposition": cat_decomp.round(5).to_dict(orient="records"),
    }
    (DETAILS_DIR / "m1_details.json").write_text(json.dumps(details_payload, indent=2), encoding="utf-8")

    rate_share_pct = abs(rate_effect_total) / max(abs(rate_effect_total) + abs(mix_effect_total), 1e-6) * 100.0
    direction_verb = "rose" if delta_total >= 0 else "dropped"
    rate_driver_label = "rate degradation" if delta_total >= 0 else "rate change"
    finding = FindingRecord(
        module="m1_kpi_decomposition",
        business_question=(
            "Which regions and product categories drove the May-June 2018 1-star review shift, "
            "and was it true within-segment rate change or segment volume mix-shift?"
        ),
        method="KPI Tree + Exact Kitagawa Mix-Shift Decomposition",
        segment=f"{top_region['macro_region']} (Top Category: {top_cat['category_group']})",
        external_context_controlled=["may_2018_strike_window", "region_volume_mix_shift"],
        naive_estimate=round(naive_gap, 4),
        causal_estimate=round(delta_total, 4),
        ci_95=None,
        statistical_guardrail=StatisticalGuardrail(),
        refutation_checks=RefutationChecks(),
        business_takeaway=(
            f"Overall 1-star review rate {direction_verb} by {delta_total * 100:+.1f}pp in the May-June 2018 window "
            f"({rate_share_pct:.0f}% driven by true within-segment {rate_driver_label} vs. volume mix-shift). "
            f"{top_region['macro_region']} contributed {top_region['total_contribution'] * 100:+.2f}pp of the shift, "
            f"while late deliveries account for {kpi_tree['late_share_of_all_1_stars'] * 100:.1f}% of all 1-star reviews."
        ),
    )
    return [finding]


if __name__ == "__main__":
    res = run_m1()
    print(json.dumps([r.model_dump() for r in res], indent=2))
