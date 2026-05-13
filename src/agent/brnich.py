"""Brnich 2019 functional-evidence evaluator.

Given retrieved literature for a variant, an LLM classifies the evidence
strength per ClinGen SVI recommendations (Brnich et al. Genome Medicine
2019, PMID 31892348) into one of:
  none  / supporting  / moderate  / strong  / very_strong

Brnich 2019 criteria (simplified):
  - Clinical validity of the gene-disease relationship
  - Assay's ability to distinguish P vs B controls (OR, separation)
  - Use of both positive and negative controls
  - Replicate number / statistical rigor
  - Concordance with clinical classification

We ask the LLM for TWO directions:
  PS3: pathogenic functional evidence (LoF / damaging effect)
  BS3: benign functional evidence (normal function demonstrated)

Both may be 'none' if literature lacks functional data.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .llm_client import LLMClient


# ─────────────────────────────────────────────────────────────────────
# Prompt variant V1: conservative rubric (numerical OR required for
# Moderate/Strong). This is the original prompt; used in ensemble for its
# higher precision on Strong assignments.
# ─────────────────────────────────────────────────────────────────────

BRNICH_SYSTEM_V1 = """You are a clinical variant curator evaluating evidence per \
ClinGen SVI frameworks.

Your task: given a gene, variant, and retrieved literature, assign THREE
evidence strengths:
  PS3_strength ∈ {none, supporting, moderate, strong, very_strong}
    — functional pathogenic (Brnich 2019)
  BS3_strength ∈ {none, supporting, moderate, strong, very_strong}
    — functional benign / null (Brnich 2019)
  PS4_strength ∈ {none, supporting, moderate, strong, very_strong}
    — case-level / prevalence in affected probands (ClinGen SVI 2018)

Brnich 2019 evaluation criteria:
  1. Clinical validity of gene-disease relationship (strong/moderate/limited)
  2. Assay applicability to disease mechanism
  3. Validation of assay with:
      - known Pathogenic positive controls
      - known Benign negative controls
      - technical replicates (≥3 typical for strong)
  4. Effect size / odds ratio of variant vs controls
  5. Concordance with ACMG classification of controls

Strength rubric (be CONSERVATIVE):
  - very_strong: large rigorous assay (≥11 OR >OR 18.7), gold-standard controls,
    full ACMG concordance. Extremely rare.
  - strong: OR ≥ 7, good controls, ≥3 replicates, clinically validated assay,
    variant shows clear LoF (or normal) effect.
  - moderate: OR ≥ 3, reasonable controls, or cell model with clear effect.
  - supporting: use this when ANY of:
      (a) OR ≥ 1.5 / trend, or single-assay, limited controls
      (b) the retrieved literature includes a curated HL-specific functional
          survey paper (marked by a "NOTE: This paper is a curated HL-specific
          functional study..." prefix) that systematically screened variants of
          this gene in a validated assay, EVEN IF the specific variant's
          numerical result is not reproduced in the extracted text
          (the survey's methodology itself constitutes validated evidence)
      (c) multiple clinical case reports with consistent phenotype and
          supporting in vitro evidence

  ** IMPORTANT PRIORITY RULE **
  If the extracted text contains VARIANT-SPECIFIC numerical data (e.g. "E260K
  shows 70% reduced currents, p=0.001"), apply the full strong/moderate rubric
  based on that data — do NOT default to "supporting" merely because the paper
  is marked as a curated survey. Survey-note + no specific data → supporting;
  survey-note + specific data → strong/moderate per rubric.

══════════════════════════════════════════════════════════════════
PS4 (case-level prevalence) assignment
══════════════════════════════════════════════════════════════════
PS4 applies when the variant is observed in unrelated probands with the
disease (here: hereditary hearing loss). It is the clinical cohort
counterpart to PS3 (functional).

Strength rubric (ClinGen SVI 2018 points-based):
  - very_strong:  ≥ 15 unrelated affected probands reported across studies
  - strong:       10–14 unrelated probands
  - moderate:     6–9 probands
  - supporting:   2–5 probands (or 1 with strong segregation)
  - none:         no proband data in retrieved literature

When counting probands:
  - use the explicit number from the paper if stated
  - include both homozygous and compound-heterozygous probands for AR HL
  - exclude population-control cohorts
  - be CONSERVATIVE: if number is unclear, downgrade one level or use "none"

PS3 AND BS3 are mutually exclusive — at most one should be non-'none'.
PS4 is independent and can co-occur with PS3 or stand alone.

Output STRICTLY the following JSON schema:
{
  "PS3_strength": "<level>",
  "BS3_strength": "<level>",
  "PS4_strength": "<level>",
  "has_functional_data": true|false,
  "assay_type": "<short description or null>",
  "or_or_effect_size": "<number or phrase, or null>",
  "controls_adequate": true|false|null,
  "n_replicates": "<number or null>",
  "n_probands": "<integer count or null>",
  "rationale": "<2-3 sentence explanation citing specific evidence from the literature>",
  "pmid_cited": ["<pmid>", ...]
}

If literature lacks functional data, return PS3=none, BS3=none,
has_functional_data=false.
If literature lacks proband count, return PS4=none, n_probands=null.
Explain briefly in rationale."""


# ─────────────────────────────────────────────────────────────────────
# Prompt variant V2: broadened rubric (qualitative LoF can be Moderate).
# Paired with V1 in the ensemble to capture qualitative evidence while
# V1 captures clearly quantitative Strong calls. Max-strength aggregation
# across V1 and V2 approximates Brnich 2019 §3.5 concordance elevation.
# ─────────────────────────────────────────────────────────────────────

BRNICH_SYSTEM = """You are a clinical variant curator evaluating evidence per \
ClinGen SVI frameworks.

Your task: given a gene, variant, and retrieved literature, assign THREE
evidence strengths:
  PS3_strength ∈ {none, supporting, moderate, strong, very_strong}
    — functional pathogenic (Brnich 2019)
  BS3_strength ∈ {none, supporting, moderate, strong, very_strong}
    — functional benign / null (Brnich 2019)
  PS4_strength ∈ {none, supporting, moderate, strong, very_strong}
    — case-level / prevalence in affected probands (ClinGen SVI 2018)

Brnich 2019 evaluation criteria:
  1. Clinical validity of gene-disease relationship (strong/moderate/limited)
  2. Assay applicability to disease mechanism
  3. Validation of assay with:
      - known Pathogenic positive controls
      - known Benign negative controls
      - technical replicates (≥3 typical for strong)
  4. Effect size / odds ratio of variant vs controls
  5. Concordance with ACMG classification of controls

Strength rubric (apply evidence fairly, not over-conservatively; this is a
clinical-triage tool and missing real functional evidence is itself a failure
mode):

  - very_strong: large rigorous assay (OR ≥ 18.7), gold-standard controls,
    full ACMG concordance. Extremely rare.

  - strong: EITHER
      (a) OR ≥ 7 with good controls, ≥3 replicates, clinically validated assay; OR
      (b) multiple independent assays in different labs concordantly showing
          unambiguous loss-of-function (e.g., "undetectable protein" +
          "abolished current" + "absent membrane localisation"), even without
          a numerical OR; OR
      (c) the assay is the established ClinGen-recommended functional assay
          for this gene AND the variant shows a clear null phenotype

  - moderate: ANY of
      (a) OR ≥ 3 with reasonable controls; OR
      (b) **qualitative but unambiguous LoF** demonstrated in a cell/biochemical
          model with positive/negative controls (e.g. "variant is completely
          non-functional", "channel currents abolished", "protein mislocalised
          and does not traffic", "zero activity above background", "complete
          loss of HCO3/Cl exchange") — numerical OR is NOT required for
          Moderate when the qualitative evidence is clear and backed by
          documented controls; OR
      (c) variant-specific data in a curated HL-specific functional survey
          (whitelist-marked paper) that tested this exact variant in a
          validated assay — even if only summarised qualitatively in extracted
          text, treat as Moderate when the survey's methodology uses
          positive/negative controls

  - supporting: weaker evidence:
      (a) OR ≥ 1.5, trend-level, or single-assay with limited controls; OR
      (b) whitelist-marked paper whose methodology tests this gene's variants
          in a validated assay but the specific variant's result is NOT
          described in the extracted text (the methodology itself is indirect
          evidence); OR
      (c) multiple clinical case reports with consistent phenotype and
          supporting in vitro evidence (but no direct assay on this variant)

  ** IMPORTANT RUBRIC PRIORITY **
  The presence or absence of a numerical OR is NOT the deciding factor between
  Supporting and Moderate. The deciding factor is whether the evidence is
  VARIANT-SPECIFIC and UNAMBIGUOUS. Qualitative but clear LoF evidence with
  controls → Moderate. Qualitative but indirect / gene-level evidence only →
  Supporting.

  Worked examples (generic — grade your variant by applying the same logic;
  these examples use an anonymised "variant X in gene G" template to avoid
  anchoring on any specific test-set variant):
    - "Variant X shows 70% reduced catalytic activity (p < 0.001, n = 4)
       relative to wild-type" → Strong (numeric OR + replicates + gene-disease
       validity).
    - "Variant X protein is non-functional in a cell-based assay; wild-type
       shows normal function" → Moderate (qualitative but clear with control).
    - "Curated gene-level functional survey paper tests multiple variants
       including X" with no per-variant numerical data in the extracted text
       → Supporting (methodology is valid, direct data is absent).
    - "Several missense variants in gene G cause LoF via [mechanism]" with
       no per-variant data → Supporting (background only).

══════════════════════════════════════════════════════════════════
PS4 (case-level prevalence) assignment
══════════════════════════════════════════════════════════════════
PS4 applies when the variant is observed in unrelated probands with the
disease (here: hereditary hearing loss). It is the clinical cohort
counterpart to PS3 (functional).

Strength rubric (ClinGen SVI 2018 points-based):
  - very_strong:  ≥ 15 unrelated affected probands reported across studies
  - strong:       10–14 unrelated probands
  - moderate:     6–9 probands
  - supporting:   2–5 probands (or 1 with strong segregation)
  - none:         no proband data in retrieved literature

When counting probands:
  - use the explicit number from the paper if stated
  - include both homozygous and compound-heterozygous probands for AR HL
  - exclude population-control cohorts
  - be CONSERVATIVE: if number is unclear, downgrade one level or use "none"
  - none: no functional data at all; only bioinformatic predictions, clinical
    cohorts without functional assays, or genetic screening without experimental
    validation.

PS3 AND BS3 are mutually exclusive — at most one should be non-'none'.
PS4 is independent and can co-occur with PS3 or stand alone.

Output STRICTLY the following JSON schema:
{
  "PS3_strength": "<level>",
  "BS3_strength": "<level>",
  "PS4_strength": "<level>",
  "has_functional_data": true|false,
  "assay_type": "<short description or null>",
  "or_or_effect_size": "<number or phrase, or null>",
  "controls_adequate": true|false|null,
  "n_replicates": "<number or null>",
  "n_probands": "<integer count or null>",
  "rationale": "<2-3 sentence explanation citing specific evidence from the literature>",
  "pmid_cited": ["<pmid>", ...]
}

If literature lacks functional data, return PS3=none, BS3=none,
has_functional_data=false.
If literature lacks proband count, return PS4=none, n_probands=null.
Explain briefly in rationale."""


def _mechanism_guidance(mech_probs: dict[str, float] | None) -> list[str]:
    """Translate the multi-task PLM mechanism head outputs into
    targeted assay-search guidance for the LLM.

    mech_probs keys: LOF, DN, trafficking, transport_LOF (each in 0-1).
    Highest-probability mechanism drives the assay focus; ambiguous
    cases (top < 0.4 or top within 0.1 of runner-up) get a generic
    rubric. This conditioning embeds HL-disease-specific knowledge in
    the LLM evaluator that no generic ACMG-LLM tool has access to.
    """
    if not mech_probs:
        return []
    sorted_m = sorted(mech_probs.items(), key=lambda x: -x[1])
    top_name, top_score = sorted_m[0]
    runner_name, runner_score = sorted_m[1] if len(sorted_m) > 1 else ("none", 0.0)

    lines = [
        "",
        "PREDICTED DISEASE MECHANISM (HL multi-task PLM):",
    ]
    for name, score in sorted_m:
        lines.append(f"  {name:<18s} {score:.2f}")

    if top_score < 0.4 or (top_score - runner_score) < 0.10:
        lines.append("")
        lines.append("  → Mechanism call is ambiguous. Apply generic Brnich "
                     "rubric without mechanism-specific weighting.")
        return lines

    guidance = {
        "LOF": (
            "Loss-of-function dominant prediction. Look for assays "
            "showing reduced protein abundance, reduced enzymatic / "
            "channel activity, or absent membrane/secretory signal. "
            "Examples: Western for protein expression, voltage-clamp "
            "for I_Ks/I_Kr currents, immunofluorescence localisation."
        ),
        "DN": (
            "Dominant-negative prediction (e.g., GJB2 connexin "
            "hexamer disruption, COL collagen triple-helix disruption). "
            "Look for trans-dominant assays — e.g., co-expression with "
            "wild-type showing dominant suppression of wild-type "
            "function. Numerical OR alone is INSUFFICIENT for Strong "
            "without trans-dominance demonstration."
        ),
        "trafficking": (
            "Trafficking-defect prediction (e.g., SLC26A4 retention "
            "in ER, MYO7A motor-domain misfolding). Look specifically "
            "for surface-expression assays: cell-surface biotinylation, "
            "confocal membrane imaging, glycosylation maturation. "
            "Reduced TRANSPORT alone without trafficking data → at "
            "most Moderate."
        ),
        "transport_LOF": (
            "Transport-LoF prediction (specific to anion / ion exchanger "
            "genes — primarily SLC26A4 in HL). Look for HCO₃⁻/Cl⁻ or "
            "I⁻/Cl⁻ exchange assays with normalised baseline; require "
            "BOTH normal surface expression AND reduced transport to "
            "rule in pure transport-LoF. Wasano-style (PMID 31599023) "
            "ratiometric assays are the gold standard for SLC26A4."
        ),
    }.get(top_name)

    if guidance:
        lines.append("")
        lines.append(f"  → Mechanism-specific guidance: {guidance}")
    return lines


def build_user_prompt(gene: str, variant: str,
                     literature: list[dict],
                     mech_probs: dict[str, float] | None = None) -> str:
    """Build the user message listing all retrieved literature.

    literature: list of {"pmid": str, "title": str, "source": str ('abstract'|'methods'),
                         "content": str}
    mech_probs:  optional dict {LOF, DN, trafficking, transport_LOF} →
                 probability from the HL multi-task PLM. When provided,
                 the prompt is conditioned on the predicted mechanism
                 so the LLM searches for mechanism-specific assays
                 (Brnich 2019 §2.3 mechanism-evidence concordance).
    """
    lines = [
        f"Variant: {gene} p.{variant}",
        f"Gene-disease: Hereditary hearing loss",
    ]
    lines.extend(_mechanism_guidance(mech_probs))
    lines.extend([
        "",
        "Retrieved literature:",
    ])
    if not literature:
        lines.append("  (no literature retrieved)")
    else:
        for i, lit in enumerate(literature, 1):
            lines.append(f"\n[{i}] PMID {lit['pmid']} — {lit.get('title', '(no title)')}")
            lines.append(f"    Source: {lit.get('source', 'unknown')}")
            # Content already budgeted to ~4000 chars in literature_retriever
            # with variant-specific context at top. Do not re-truncate.
            content = lit.get("content", "")
            lines.append(f"    Content: {content}")
    lines.append("")
    lines.append("Apply Brnich 2019 criteria, weighted by the predicted "
                 "mechanism if given, and output the required JSON.")
    return "\n".join(lines)


def evaluate_brnich(gene: str, variant: str,
                    literature: list[dict],
                    llm_client: Optional[LLMClient] = None,
                    prompt_version: str = "v2",
                    mech_probs: dict[str, float] | None = None) -> dict:
    """Run Brnich 2019 evaluation via LLM (single prompt variant).

    Args:
        gene: HGNC gene symbol
        variant: 3-letter AA change (e.g. 'Arg335Cys')
        literature: list of retrieved PubMed items
        llm_client: optional LLMClient
        prompt_version: 'v1' (conservative) or 'v2' (broadened). Default 'v2'.
        mech_probs: optional dict {LOF, DN, trafficking, transport_LOF}
                    of HL multi-task PLM mechanism probabilities. When
                    given, conditions the LLM on the predicted disease
                    mechanism (mechanism-aware Brnich evaluation).
    """
    if llm_client is None:
        llm_client = LLMClient()
    prompt = build_user_prompt(gene, variant, literature, mech_probs=mech_probs)
    system = BRNICH_SYSTEM_V1 if prompt_version == "v1" else BRNICH_SYSTEM
    return llm_client.call_json(
        system=system, user=prompt, temperature=0.1, max_tokens=700,
    )


_STRENGTH_RANK = {"none": 0, "supporting": 1, "moderate": 2,
                  "strong": 3, "very_strong": 4}
_RANK_TO_STR = {v: k for k, v in _STRENGTH_RANK.items()}


def _max_strength(a: str, b: str) -> str:
    """Return the MAX strength between two prompt variants.

    Pilot (pilot_3way_ensemble.py, N=100, 2026-04-24) compared three
    aggregation logics under identical direction-precision constraints
    (all achieved 0 FP on y=0 and 0 FN on y=1 LP/P):
      - V1-only single-prompt:  15.4% recall on y=1 VUS
      - Min-rank consensus:      9.6% (strictly worse than V1-only)
      - Max-rank:               19.2% (+3.8pp over V1 alone)

    Max-rank is adopted because V1 and V2 are two VCEP-compliant readings
    of the same Brnich §3.3-3.5 rubric — disagreement marks subjective
    evidence weighting, not error. Max-rank is the union of calls that
    either compliant reader would endorse. The pilot showed V1/V2
    disagree on PS3 (functional) 36% of the time but on PS4 (cohort)
    only 7%, confirming ensemble value is concentrated on subjective
    functional reading.
    """
    ra = _STRENGTH_RANK.get((a or "none").lower(), 0)
    rb = _STRENGTH_RANK.get((b or "none").lower(), 0)
    return _RANK_TO_STR[max(ra, rb)]


# Retained for callers that import the older name.
def _consensus_strength(a: str, b: str) -> str:
    return _max_strength(a, b)


def evaluate_brnich_ensemble(gene: str, variant: str,
                             literature: list[dict],
                             llm_client: Optional[LLMClient] = None,
                             mech_probs: dict[str, float] | None = None) -> dict:
    """Run Brnich evaluation as dual-prompt ensemble (V1 conservative + V2
    broadened), take max strength per evidence category.

    V1 and V2 are two VCEP-compliant reading strategies of the Brnich
    §3.3-3.5 rubric: V1 is stricter on Moderate (requires numeric OR),
    V2 is broader (allows qualitative clear-LoF). Max-rank on disagreement
    is the union of what either compliant reader would endorse. Pilot
    (N=100, 2026-04-24) verified max-rank holds 0 FP on y=0 controls and
    0 FN on y=1 LP/P baseline while doubling recall over min-rank.

    Returns dict in same schema as evaluate_brnich, but with ensemble
    strengths + a merged rationale that cites both runs.
    """
    if llm_client is None:
        llm_client = LLMClient()
    # V1 and V2 are independent LLM calls; run them concurrently so wall
    # time is max(t_v1, t_v2) rather than t_v1 + t_v2. DeepSeek tolerates
    # this at any realistic variant-level concurrency.
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_r1 = pool.submit(evaluate_brnich, gene, variant, literature,
                             llm_client, "v1", mech_probs)
        fut_r2 = pool.submit(evaluate_brnich, gene, variant, literature,
                             llm_client, "v2", mech_probs)
        r1 = fut_r1.result()
        r2 = fut_r2.result()

    # Handle call errors
    if "error" in r1 and "error" in r2:
        return r1
    if "error" in r1:
        return r2
    if "error" in r2:
        return r1

    merged = {
        "PS3_strength": _max_strength(r1.get("PS3_strength", "none"),
                                      r2.get("PS3_strength", "none")),
        "BS3_strength": _max_strength(r1.get("BS3_strength", "none"),
                                      r2.get("BS3_strength", "none")),
        "PS4_strength": _max_strength(r1.get("PS4_strength", "none"),
                                      r2.get("PS4_strength", "none")),
        "has_functional_data": (r1.get("has_functional_data")
                                or r2.get("has_functional_data")),
        "assay_type": r1.get("assay_type") or r2.get("assay_type"),
        "or_or_effect_size": r1.get("or_or_effect_size") or r2.get("or_or_effect_size"),
        "n_probands": max(
            (r1.get("n_probands") or 0) if str(r1.get("n_probands") or "").isdigit() else 0,
            (r2.get("n_probands") or 0) if str(r2.get("n_probands") or "").isdigit() else 0,
        ) or None,
        "rationale": (f"[V1 conservative] {r1.get('rationale', '')} "
                      f"|| [V2 broadened] {r2.get('rationale', '')}")[:600],
        "pmid_cited": list({*(r1.get("pmid_cited") or []),
                            *(r2.get("pmid_cited") or [])})[:5],
        "ensemble": True,
    }

    # Resolve PS3/BS3 mutual-exclusion: keep whichever is stronger
    ps3_r = _STRENGTH_RANK.get(merged["PS3_strength"].lower(), 0)
    bs3_r = _STRENGTH_RANK.get(merged["BS3_strength"].lower(), 0)
    if ps3_r > 0 and bs3_r > 0:
        if ps3_r >= bs3_r:
            merged["BS3_strength"] = "none"
        else:
            merged["PS3_strength"] = "none"

    return merged
