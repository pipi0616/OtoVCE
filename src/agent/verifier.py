"""LLM verifier pass on confident rule-engine calls.

For every variant where the rule engine + HHL prior produced a confident
classification (P / LP / LB / B), independently ask an LLM to read the
retrieved literature and answer: does the published evidence SUPPORT,
CONTRADICT, or stay SILENT relative to the assigned classification?

Purpose:
  - Defends the 0-FP / 0-FN claim against the reviewer attack
    "calibrated AUC on a leakage-tainted ClinVar — could collapse on
    a true blind set".
  - Provides a literature-backed second opinion that can DEMOTE confident
    calls to LP→VUS or LB→VUS when the LLM finds direct contradicting
    evidence.

Design decisions:
  - Verifier NEVER promotes (LB → LP). Only demotes or leaves unchanged.
    Promotion is the job of the Brnich PS3 / BS3 / PS4 evaluator.
  - Verifier sees the same retrieved literature as Brnich (5-source
    merger, ±800 char variant contexts) but a different prompt.
  - Verifier is invoked on confident non-debate cases — exactly the
    population that currently bypasses the LLM entirely.

API:
    verify_classification(v, current_class, retrieved_lit, llm_client)
      → {"verdict": "support" | "contradict" | "silent",
         "demotion": "none" | "to_vus",
         "rationale": str, "pmids_cited": [...]}
"""
from __future__ import annotations

from typing import Optional

from src.rules.context import Variant
from src.agent.llm_client import LLMClient


VERIFIER_SYSTEM = """You are an independent variant-curation auditor.

Given a gene, variant, a current proposed classification, and retrieved
literature, decide ONE of three verdicts:

  - SUPPORT      the literature is consistent with the proposed
                  classification.
  - CONTRADICT   the literature provides DIRECT evidence inconsistent
                  with the proposed classification (e.g., functional
                  assay shows normal function for a Likely-pathogenic
                  call; or repeated co-segregation in affected probands
                  for a Likely-benign call).
  - SILENT       the literature does not address this variant
                  specifically; cannot confirm or refute.

You are an AUDITOR. You should be CONSERVATIVE about contradiction:
return CONTRADICT only when the literature contains variant-specific
experimental evidence in the OPPOSITE direction. Indirect evidence,
gene-level reasoning, or population-frequency arguments are NOT enough
to contradict a confident classification.

Output STRICT JSON:
{
  "verdict": "support" | "contradict" | "silent",
  "rationale": "<2-3 sentences citing specific literature passages>",
  "pmids_cited": ["<pmid>", ...]
}"""


def _build_verifier_prompt(gene: str, variant: str,
                           current_class: str,
                           literature: list[dict]) -> str:
    lines = [
        f"Variant: {gene} p.{variant}",
        f"Current proposed classification: {current_class}",
        "",
        "Retrieved literature:",
    ]
    if not literature:
        lines.append("  (no literature retrieved)")
    else:
        for i, lit in enumerate(literature, 1):
            lines.append(
                f"\n[{i}] PMID {lit['pmid']} — {lit.get('title', '')}"
            )
            lines.append(f"    Source: {lit.get('source', 'unknown')}")
            lines.append(f"    Content: {lit.get('content', '')}")
    lines.append("")
    lines.append("Audit the proposed classification and output the required JSON.")
    return "\n".join(lines)


def verify_classification(v: Variant, current_class: str,
                          literature: list[dict],
                          llm_client: Optional[LLMClient] = None) -> dict:
    """Run a single LLM verifier pass.

    Args:
        v:              Variant
        current_class:  one of "Pathogenic" / "Likely pathogenic" /
                        "Likely benign" / "Benign"
        literature:     records from format_for_llm()
        llm_client:     LLMClient (created if None)

    Returns:
        dict with: verdict, rationale, pmids_cited, demotion
    """
    if llm_client is None:
        llm_client = LLMClient()
    user = _build_verifier_prompt(v.gene, v.protein_change,
                                  current_class, literature)
    out = llm_client.call_json(
        system=VERIFIER_SYSTEM, user=user,
        temperature=0.1, max_tokens=400,
    )
    if "error" in out:
        return {"verdict": "silent", "rationale": "(LLM error)",
                "pmids_cited": [], "demotion": "none",
                "error": out["error"]}

    verdict = (out.get("verdict") or "silent").lower().strip()
    if verdict not in ("support", "contradict", "silent"):
        verdict = "silent"

    # The verifier ONLY demotes confident → VUS on contradiction. It
    # never promotes (LB → LP) — that's Brnich PS3/BS3/PS4 territory.
    demotion = "to_vus" if verdict == "contradict" else "none"

    return {
        "verdict": verdict,
        "rationale": (out.get("rationale") or "")[:400],
        "pmids_cited": list(out.get("pmids_cited") or [])[:5],
        "demotion": demotion,
    }
