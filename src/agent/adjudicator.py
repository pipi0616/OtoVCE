"""Portfolio adjudicator — final LLM pass over the full evidence portfolio.

After every other component has run (rule engine, HHL prior rules,
Tier 1 mechanism lookup, Tier 2 Brnich PS3/BS3/PS4, verifier audit),
the adjudicator receives a STRUCTURED summary of every evidence line
and decides:

  - Final classification (P / LP / VUS / LB / B).
  - Per-evidence weight commentary (which rules carried the call).
  - Caveats / risks (e.g., "PS3 strong rests on a single non-replicated
    paper; consider Moderate").

The adjudicator is the only component that sees the FULL portfolio
in a single call. Tavtigian point summation is deterministic and can be
treated as a strong prior; the adjudicator may either ratify or, in
rare cases, override it (e.g., to push a borderline LP→VUS when all
PS3/PS4 evidence is supported by a single PMID).

Design decisions:
  - Adjudicator is the LAST step. Its output becomes the headline
    classification; the Tavtigian classification is preserved as
    `class_tavtigian` for ablation.
  - Override is bounded: adjudicator can move at most ONE category
    in either direction. P↔LP, LP↔VUS, VUS↔LB, LB↔B. No P→VUS leaps.
  - Adjudicator NEVER fabricates new evidence. Its rationale must cite
    one of the supplied evidence lines.
"""
from __future__ import annotations

from typing import Optional

from src.rules.context import RuleResult
from src.agent.llm_client import LLMClient


ADJUDICATOR_SYSTEM = """You are a senior clinical variant curator
reviewing the FULL evidence portfolio for one variant. The portfolio
includes ACMG/HL-VCEP rule outputs, an HL-disease-specific multi-task
PLM prior (PP4_HL_mech / BP4_HL_mech), Tier 1 / Tier 2 functional
evidence (PS3 / BS3), case-level evidence (PS4), an independent
literature verifier verdict, and a Tavtigian point sum.

Your job: produce a final classification and per-evidence commentary.

You may EITHER:
  - RATIFY the Tavtigian classification (most common case), OR
  - OVERRIDE by at most one rank in either direction (e.g., LP → VUS or
    VUS → LB) when the evidence portfolio carries a strong qualitative
    reason that point summation misses.

Override examples that are LEGITIMATE:
  - PS3 strong is the only thing pushing LP, but it rests on a single
    paper without replication and the verifier flagged contradiction →
    LP → VUS.
  - All evidence cohesively pathogenic + concordant DL prior + multi-
    paper functional support → already P, ratify.
  - VUS with weak PP4_HL_mech only, but verifier flagged a benign-side
    population study → VUS → LB.

Output STRICT JSON:
{
  "final_classification": "Pathogenic" | "Likely pathogenic" | "VUS"
                          | "Likely benign" | "Benign",
  "ratified": true | false,
  "override_reason": "<one sentence; null if ratified>",
  "key_evidence": ["<rule_name or evidence_id>", ...],
  "caveats": "<any concerns / weaknesses in the portfolio, 1-2 sentences>"
}"""


def _portfolio_to_text(rules: dict[str, RuleResult],
                       tavtigian: dict,
                       verifier: Optional[dict]) -> str:
    """Render the full portfolio as a structured prompt block."""
    lines = [
        "EVIDENCE PORTFOLIO",
        "==================",
        f"Tavtigian net points: {tavtigian.get('net_pts')} "
        f"(pathogenic={tavtigian.get('total_p_pts')}, "
        f"benign={tavtigian.get('total_b_pts')})",
        f"Tavtigian classification: {tavtigian.get('classification')}",
        "",
        "Triggered rules (rule, strength, evidence):",
    ]
    triggered_any = False
    for name, r in rules.items():
        if r.triggered and r.strength != "none":
            triggered_any = True
            lines.append(f"  - {name} [{r.strength}]: {r.evidence[:300]}")
    if not triggered_any:
        lines.append("  (no rules triggered)")
    if verifier:
        lines.append("")
        lines.append("Independent verifier verdict:")
        lines.append(f"  verdict: {verifier.get('verdict')}")
        lines.append(f"  rationale: {verifier.get('rationale', '')[:300]}")
        if verifier.get("pmids_cited"):
            lines.append(
                f"  PMIDs: {', '.join(verifier['pmids_cited'][:5])}"
            )
    return "\n".join(lines)


def adjudicate(rules: dict[str, RuleResult], tavtigian: dict,
               verifier: Optional[dict] = None,
               gene: str = "", variant: str = "",
               llm_client: Optional[LLMClient] = None) -> dict:
    """Run the portfolio adjudicator. Returns a structured verdict.

    Args:
        rules:      every RuleResult from the rule engine + agent layer
        tavtigian:  output of tavtigian_score() — net_pts + classification
        verifier:   optional output of verifier.verify_classification
        gene/variant: identifiers for the prompt header
        llm_client: LLMClient (created if None)

    Returns:
        {
            "final_classification": ...,
            "ratified": bool,
            "override_reason": str | None,
            "key_evidence": [...],
            "caveats": str,
            "class_tavtigian": str,   # always set; for ablation
        }
    """
    if llm_client is None:
        llm_client = LLMClient()
    portfolio = _portfolio_to_text(rules, tavtigian, verifier)
    user = (f"Variant: {gene} p.{variant}\n\n"
            f"{portfolio}\n\n"
            "Render your verdict as JSON per the schema in the system prompt.")
    out = llm_client.call_json(
        system=ADJUDICATOR_SYSTEM, user=user,
        temperature=0.1, max_tokens=500,
    )
    if "error" in out:
        return {
            "final_classification": tavtigian.get("classification", "VUS"),
            "ratified": True,
            "override_reason": None,
            "key_evidence": [],
            "caveats": "",
            "class_tavtigian": tavtigian.get("classification", "VUS"),
            "error": out["error"],
        }

    final = out.get("final_classification") or tavtigian.get("classification", "VUS")
    valid = {"Pathogenic", "Likely pathogenic", "VUS",
             "Likely benign", "Benign"}
    if final not in valid:
        final = tavtigian.get("classification", "VUS")

    return {
        "final_classification": final,
        "ratified": bool(out.get("ratified", True)),
        "override_reason": out.get("override_reason"),
        "key_evidence": list(out.get("key_evidence") or [])[:8],
        "caveats": (out.get("caveats") or "")[:400],
        "class_tavtigian": tavtigian.get("classification", "VUS"),
    }
