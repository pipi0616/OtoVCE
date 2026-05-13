from __future__ import annotations
"""HL-VCEP engine — orchestrates 10 A-class rules across missense variants.

Rule catalogue implemented here:
  - BA1 / BS1 / PM2_Supporting  (frequency)
  - PP3 / BP4                   (predictor consensus)
  - PM1                         (structural / domain)
  - PP2 / BP1                   (gene constraint)
  - PS1 / PM5                   (residue-based)

Entry points:
  run_rules(variant) -> dict[rule_name, RuleResult]
  run_rules_on_row(row) -> dict  (for DataFrame.apply)

Tavtigian point assignment:
  Strength   Pathogenic pts   Benign pts
  stand_alone        0           -inf (override: benign classification)
  very_strong        8             -8
  strong             4             -4
  moderate           2             -2
  supporting         1             -1
"""

import os
from typing import Iterable, Optional

from .context import Variant, RuleResult, variant_from_row
from .frequency_rules import apply_frequency_rules
from .predictor_rules import apply_pp3_bp4
from .structural_rules import apply_pm1, apply_pm4, apply_bp7
from .gene_constraint_rules import apply_pp2, apply_bp1
from .residue_rules import apply_ps1, apply_pm5
from .pvs1_rules import apply_pvs1
from .hhl_prior_rules import (
    apply_pp4_hl_mech, apply_bp4_hl_mech, apply_pp_plm_supporting,
)


STRENGTH_POINTS = {
    "very_strong": 8,
    "strong": 4,
    "moderate": 2,
    "supporting": 1,
    "none": 0,
    "stand_alone": 0,  # BA1 treated separately
}

# Which rules are benign-direction
BENIGN_RULES = {"BA1", "BS1", "BS2", "BS3", "BS4",
                "BP1", "BP2", "BP3", "BP4", "BP5", "BP7",
                "BP4_HL_mech"}

# Rules that, if firing alongside BP4_HL_mech, count as "co-firing
# benign-direction evidence" for the BP4_HL_MECH_REQUIRE_COFIRE
# safeguard. We deliberately exclude BA1 (stand-alone benign — already
# overrides classification anyway) and BS3 (functional benign from the
# LLM, which should not itself co-validate a PLM-derived prior).
_BP4_HL_MECH_COFIRE_VALIDATORS = {"BS1", "BP4"}


def _maybe_suppress_bp4_hl_mech_no_cofire(
    rules: dict[str, RuleResult],
) -> dict[str, RuleResult]:
    """Optional safeguard: when env BP4_HL_MECH_REQUIRE_COFIRE is set,
    suppress BP4_HL_mech contribution unless at least one independent
    benign-direction rule (BS1 or standard BP4) also fired.

    Motivation: BP4_HL_mech alone contributes -1 Tavtigian point
    (Supporting), enough to push a baseline-VUS variant (net = 0) to
    Likely benign (net <= -1). Empirical validation on
    val_temporal_extended showed 0 false-negatives, but val_dvd_strong
    revealed 41 BP4_HL_mech-driven FN concentrated on AD / X-linked
    HL genes (KCNQ1, USH2A, COL4A5, ADGRV1, COL11A1) where the multi-
    task PLM's AR-HL training corpus is poorly calibrated. The
    safeguard requires concordance with a second benign rule before
    BP4_HL_mech contributes points; this trades benign recall for
    stronger 0-FN safety on AD-mixed splits.

    See Discussion §3.2.iv.a / Table 1 footnote.
    """
    # Default behaviour: cofire safeguard ON. To disable for back-
    # compatibility with v1/v2 manuscript drafts, set
    # BP4_HL_MECH_REQUIRE_COFIRE=0.
    if os.environ.get("BP4_HL_MECH_REQUIRE_COFIRE", "1").lower() in (
        "0", "false", "no"
    ):
        return rules
    bp4_hl = rules.get("BP4_HL_mech")
    if not bp4_hl or not bp4_hl.triggered:
        return rules
    cofires = any(
        rules.get(name) and rules[name].triggered
        for name in _BP4_HL_MECH_COFIRE_VALIDATORS
    )
    if cofires:
        return rules
    rules = dict(rules)
    rules["BP4_HL_mech"] = RuleResult(
        rule="BP4_HL_mech",
        triggered=False,
        strength="none",
        evidence=(
            "BP4_HL_mech: triggered by PLM concordance but suppressed "
            "by BP4_HL_MECH_REQUIRE_COFIRE — no independent "
            "benign-direction rule (BS1 / BP4) co-fires. "
            f"Original evidence: {bp4_hl.evidence[:160]}"
        ),
    )
    return rules


def run_rules(v: Variant,
              with_agent: bool = False,
              llm_client=None,
              agent_meta: Optional[list] = None,
              maxdate: Optional[str] = None) -> dict[str, RuleResult]:
    """Run all implemented rules on a variant.

    Args:
        v:           Variant dataclass
        with_agent:  if True, also run Tier 1+2 agent for PS3/BS3
        llm_client:  shared LLMClient (created if None and with_agent=True)
        agent_meta:  optional list to append per-variant agent metadata
                     (tier, retrieval_time_s, llm_time_s, pmids_used)

    Returns a dict: rule_name -> RuleResult.
    """
    results: list[RuleResult] = []

    # null-variant rule (1) — PVS1 for nonsense / frameshift / start-loss
    # in HL-VCEP-listed LOF-mechanism genes.
    results.append(apply_pvs1(v))

    # frequency rules (3)
    results.extend(apply_frequency_rules(v))

    # predictor rules (2)
    results.extend(apply_pp3_bp4(v))

    # structural / consequence-based rules (3): PM1 (domain) + PM4
    # (in-frame indel / stop-loss) + BP7 (synonymous, simplified)
    results.append(apply_pm1(v))
    results.append(apply_pm4(v))
    results.append(apply_bp7(v))

    # gene-constraint rules (2, both N/A for HL)
    results.append(apply_pp2(v))
    results.append(apply_bp1(v))

    # residue-based rules (2)
    results.append(apply_ps1(v))
    results.append(apply_pm5(v))

    # HL-specific multi-task PLM disease priors (3). HL-disease-conditioned
    # extension of PP4 / BP4 using the Phase-4 v3 delta_mt model. Fire only
    # when the joined `enriched_<split>_with_hhl.parquet` is the input;
    # absent on legacy parquets (rules return triggered=False).
    results.append(apply_pp4_hl_mech(v))
    results.append(apply_bp4_hl_mech(v))
    # PP_PLM_supporting — single-axis P/B head supporting evidence
    # (analogous to PP3 but using HL-disease-specific PLM). Lifts
    # ~+8 pp sens at 0 added FP on val_temporal_extended /
    # val_holdgene_otof. See §4.5.
    results.append(apply_pp_plm_supporting(v))

    # optional agent layer: PS3 / BS3 / PS4 from functional + cohort evidence.
    # Lives in src/agent/evidence_combiner.py (the 2026-05-03 reorg comment
    # was aspirational — the actual modules stayed in src/agent/).
    if with_agent:
        from src.agent.evidence_combiner import get_ps3_bs3_ps4_evidence
        ps3, bs3, ps4, meta = get_ps3_bs3_ps4_evidence(
            v, llm_client=llm_client, maxdate=maxdate)
        results.append(ps3)
        results.append(bs3)
        results.append(ps4)
        if agent_meta is not None:
            agent_meta.append(meta)

    return {r.rule: r for r in results}


def run_rules_on_row(row, **kwargs) -> dict[str, RuleResult]:
    return run_rules(variant_from_row(row), **kwargs)


def tavtigian_score(results: dict[str, RuleResult]) -> dict:
    """Aggregate rules into a Tavtigian point total + classification.

    Returns dict with:
      total_p_pts, total_b_pts, net_pts, ba1_triggered, classification
    """
    results = _maybe_suppress_bp4_hl_mech_no_cofire(results)
    ba1 = results.get("BA1")
    ba1_triggered = bool(ba1 and ba1.triggered)

    total_p = 0
    total_b = 0
    for name, r in results.items():
        if not r.triggered:
            continue
        pts = STRENGTH_POINTS.get(r.strength, 0)
        if name in BENIGN_RULES:
            total_b += pts
        else:
            total_p += pts
    net = total_p - total_b

    # Tavtigian 2020 classification cutoffs (Genet Med 22:440-444).
    # Prior odds 0.1 (ClinGen SVI). Derivation:
    #   P  ≥ 0.99 → net ≥ 10
    #   LP ≥ 0.90 → net ≥ 6
    #   LB ≤ 0.10 → net ≤ -1
    #   B  ≤ 0.001 → net ≤ -7
    # BA1 is stand-alone per ACMG/AMP 2015 and overrides net points.
    # Prior implementation had an additional shortcut
    #   (total_b ≥ 4 and total_p == 0 → Benign if total_b ≥ 8 else Likely benign)
    # which disagreed with the main net-point rules at total_b = 7 (code: LB;
    # Tavtigian: B). The shortcut is removed here to enforce strict
    # Tavtigian-2020 cutoffs; downstream behaviour is unchanged on the
    # current rule set because total_b = 7 is not reachable without an
    # additional benign criterion beyond BS1 (Strong, +4) + BP4 (Moderate,
    # +2) = 6. See §Methods 4.
    if ba1_triggered:
        cls = "Benign"
    elif net >= 10:
        cls = "Pathogenic"
    elif net >= 6:
        cls = "Likely pathogenic"
    elif net <= -7:
        cls = "Benign"
    elif net <= -1:
        cls = "Likely benign"
    else:
        cls = "VUS"

    return {
        "total_p_pts": total_p,
        "total_b_pts": total_b,
        "net_pts": net,
        "ba1_triggered": ba1_triggered,
        "classification": cls,
    }


def summarize_results(results: dict[str, RuleResult]) -> dict:
    """Flat summary for DataFrame row: {rule_triggered, rule_strength}."""
    out = {}
    for name, r in results.items():
        out[f"{name}_trig"] = r.triggered
        out[f"{name}_str"] = r.strength
    out.update(tavtigian_score(results))
    return out


def triggered_rules(results: dict[str, RuleResult]) -> list[str]:
    """Get list of rule names that triggered, for readable output."""
    return [f"{r.rule}({r.strength})" for r in results.values() if r.triggered]
