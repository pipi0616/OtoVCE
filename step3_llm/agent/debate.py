"""Multi-agent ACMG debate for VUS resolution.

Three LLM personas read the same variant evidence and argue:
  1. Prosecutor: argues that the variant is pathogenic.
  2. Defender:   argues that the variant is benign.
  3. Judge:      reads both arguments + raw evidence → final classification.

Compared with the single-LLM Brnich PS3/PS4/BS3 evaluator, this design
explicitly forces the model to weigh conflicting evidence (predictor
disagreement, conflicting clinical observations) instead of mechanically
summing strengths via Tavtigian.

Designed to attack the "rule-based VUS dead-end" problem: when step2's
deterministic rules cap at VUS because patho and benign signals partially
cancel, the debate forces a final call with explicit dissent log.

Output schema (JSON-able dict):
  {
    "variant": {gene, protein_change, aa_pos},
    "prosecutor": {classification, argument, key_evidence: [...]},
    "defender":   {classification, argument, key_evidence: [...]},
    "judge":      {classification, rationale, confidence, dissent_log},
  }
"""
from __future__ import annotations

import json
from typing import Any

from step3_llm.agent.llm_client import LLMClient


# ─────────────────────────────────────────────────────────────────────
# System prompts (kept short and disciplined; ACMG-compliant framing)
# ─────────────────────────────────────────────────────────────────────

PROSECUTOR_SYSTEM = """You are a clinical geneticist arguing for a PATHOGENIC \
classification of a variant. Your role is adversarial: even when evidence is \
mixed, build the strongest possible case that the variant is Pathogenic or \
Likely pathogenic according to ACMG/AMP 2015 + HL-VCEP 2018 specifications.

Use only the evidence provided. Do NOT fabricate citations. If evidence is \
weak or absent, acknowledge it but argue the strongest plausible case.

Output STRICT JSON:
{
  "classification": "Pathogenic" | "Likely pathogenic" | "VUS",
  "confidence": 0.0–1.0,
  "argument": "<2–4 sentences arguing the case>",
  "key_evidence": ["<rule or signal>: <reasoning>", ...]
}"""

DEFENDER_SYSTEM = """You are a clinical geneticist arguing for a BENIGN \
classification of a variant. Your role is adversarial: even when evidence is \
mixed, build the strongest possible case that the variant is Benign or \
Likely benign according to ACMG/AMP 2015 + HL-VCEP 2018 specifications.

Use only the evidence provided. Do NOT fabricate citations. If evidence is \
weak or absent, acknowledge it but argue the strongest plausible case.

Output STRICT JSON:
{
  "classification": "Benign" | "Likely benign" | "VUS",
  "confidence": 0.0–1.0,
  "argument": "<2–4 sentences arguing the case>",
  "key_evidence": ["<rule or signal>: <reasoning>", ...]
}"""

JUDGE_SYSTEM = """You are an independent ACMG/AMP variant-curation expert \
(VCEP-style). Two clinical geneticists have argued opposite classifications. \
You see both arguments AND the raw evidence. Your job is to weigh the \
evidence and reach a final classification.

Rules:
  - You are NOT bound by the prosecutor or defender. They argue extremes; \
your role is to weigh.
  - If evidence is genuinely insufficient, return VUS — don't force a call.
  - Identify dissent points: which evidence the two sides disagreed on.
  - Apply ACMG/AMP combination rules but with contextual judgment (HL-VCEP \
2018 specifications take precedence on hearing-loss genes).

Output STRICT JSON:
{
  "classification": "Pathogenic" | "Likely pathogenic" | "VUS" | "Likely benign" | "Benign",
  "confidence": 0.0–1.0,
  "rationale": "<3–5 sentences explaining the weighed decision>",
  "dissent_log": ["<unresolved point or weak evidence>", ...],
  "key_decisive_evidence": ["<strongest evidence that drove the call>", ...]
}"""


# ─────────────────────────────────────────────────────────────────────
# V3-OPEN prompt (for non-blind datasets like val_dvd_strong)
# ─────────────────────────────────────────────────────────────────────
# val_dvd_strong is NOT time-split; LLM training cutoff (Jan 2024) post-
# dates most DVD entries, so prior LLM knowledge of ClinVar/DVD labels is
# unavoidable. Rather than artificially pretending no leakage, we treat
# this as a realistic clinical-deployment setting where curators (and
# LLMs) freely use public knowledge resources. Citation discipline is
# relaxed: LLM may cite well-established knowledge by descriptive phrase,
# but still must NOT fabricate specific PMIDs/DOIs that don't exist.

V3OPEN_NOTE = """
This dataset is NOT time-split. You may freely use prior knowledge of \
public sequence-variant resources (ClinVar, DVD, HGMD, gnomAD constraint, \
Brnich criteria papers) when reasoning. Cite by descriptive phrase \
("documented in ClinVar with multiple submitters as Likely pathogenic") \
rather than specific PMIDs unless you are certain the PMID exists. \
Do NOT fabricate PMIDs, author names, or DOIs.

This is realistic clinical deployment — same public knowledge available \
to a senior VCEP curator. The discipline is no longer 'pretend you've \
never seen this variant', but 'reason transparently using all available \
evidence + your training knowledge, and acknowledge the source'.
"""

PROSECUTOR_SYSTEM_V3OPEN = PROSECUTOR_SYSTEM + V3OPEN_NOTE
DEFENDER_SYSTEM_V3OPEN   = DEFENDER_SYSTEM   + V3OPEN_NOTE
JUDGE_SYSTEM_V3OPEN      = JUDGE_SYSTEM      + V3OPEN_NOTE


# ─────────────────────────────────────────────────────────────────────
# MAVE-mode judge: same as V3OPEN but ALSO outputs continuous
# p_pathogenic ∈ [0, 1] for benchmarking against wet-lab functional scores
# ─────────────────────────────────────────────────────────────────────

JUDGE_SYSTEM_MAVE = JUDGE_SYSTEM_V3OPEN + """

ADDITIONAL OUTPUT FIELDS (for wet-lab MAVE benchmarking + auditability):

  "p_pathogenic": <float 0.00–1.00, TWO decimal places, FINE-GRAINED>
  "uncertainty": "low" | "medium" | "high"
  "score_drivers": [<3–6 evidence drivers>]
  "raw_inputs_used": {<key:value of numerical inputs you actually consulted>}

CALIBRATION (use the FULL range, avoid round numbers like 0.50/0.60/0.70 —
prefer specific values like 0.42, 0.73, 0.88):
  0.95–1.00  Pathogenic (multiple strong rules + case data)
  0.85–0.95  Likely pathogenic (clear LP combination)
  0.75–0.85  LP-borderline (strong evidence, missing one rule)
  0.65–0.75  VUS leaning pathogenic (multiple supporting evidence)
  0.55–0.65  VUS neutral-pathogenic
  0.45–0.55  VUS truly ambiguous
  0.35–0.45  VUS leaning benign
  0.20–0.35  LB (single benign rule + supporting)
  0.10–0.20  Likely benign (multiple benign rules)
  0.05–0.10  Benign-borderline
  0.00–0.05  Benign (BA1 fired, healthy hom, etc)

UNCERTAINTY: "high" if many evidence categories absent (no case data, no
mechanism rule, no functional assay); "medium" if 1–2 absent; "low" if
all major categories represented.

SCORE_DRIVERS: 3–6 entries, each:
  {"evidence": "<short description of evidence>",
   "direction": "pathogenic" | "benign" | "ambiguous" | "neutral" | "uncertainty_inflater",
   "strength": "very_strong" | "strong" | "moderate" | "supporting" | "weak" | "absent"}

Include both pro-pathogenic and pro-benign drivers when present. If a
category has no data, include a driver with strength=absent and direction=
"uncertainty_inflater" — this signals to the reader that the missing
evidence is an explicit known limitation, not silently dropped.

RAW_INPUTS_USED: cite the actual numerical / categorical values you
referenced from the input evidence. Examples:
  {"PM2_strength": "supporting", "PP3_strength": "moderate",
   "REVEL": 0.87, "AlphaMissense": 0.26, "gnomAD_AF": 7.0e-6,
   "PP4_HL_mech_fired": false, "in_domain": true}

CRITICAL: only cite values that ACTUALLY APPEAR in the evidence prompt.
Do not invent or estimate values. If a value isn't in the prompt, omit it
from raw_inputs_used. This enables post-hoc fidelity audit (the auditor
will grep the source CSV against your cited values).
"""


# ─────────────────────────────────────────────────────────────────────
# Evidence formatter
# ─────────────────────────────────────────────────────────────────────

def format_evidence(row: dict) -> str:
    """Build a compact, structured evidence prompt from a step1+step2 row."""
    lines = [
        f"Gene: {row.get('gene')}",
        f"Variant: p.{row.get('protein_change')} (aa_pos {row.get('aa_pos')})",
        f"Step2 preliminary classification: {row.get('preliminary_class')} "
        f"(Tavtigian net_pts = {row.get('net_pts')})",
        "",
        "FIRED ACMG RULES:",
    ]
    rule_list = ['PVS1','PS1','PM1','PM2_Supporting','PM4','PM5','PP2','PP3',
                 'PP4_HL_mech','PP_PLM_supporting','BA1','BS1','BS2','BP1',
                 'BP4','BP7','BP4_HL_mech']
    for r in rule_list:
        if row.get(f'{r}_fired'):
            s = row.get(f'{r}_strength', 'unknown')
            e = row.get(f'{r}_evidence', '')
            lines.append(f"  {r} [strength={s}]: {e}")

    lines.append("")
    lines.append("PREDICTOR SCORES:")
    for col, label, hint in [
        ('final_revel', 'REVEL', '>0.7 P, <0.3 B'),
        ('final_cadd', 'CADD', '>25 deleterious'),
        ('final_am_score', 'AlphaMissense', '>0.564 P, <0.34 B'),
        ('mv_eve_score', 'EVE', '>0.5 P'),
        ('mv_esm1b_score', 'ESM1b', 'log-likelihood ratio'),
        ('plm_pred_pb', 'HHL-PLM', 'P(pathogenic) 0–1'),
    ]:
        v = row.get(col)
        if v is not None and str(v) != 'nan':
            try:
                lines.append(f"  {label}: {float(v):.3f}  ({hint})")
            except Exception:
                lines.append(f"  {label}: {v}  ({hint})")

    lines.append("")
    lines.append("POPULATION FREQUENCY (gnomAD):")
    if row.get('final_maf') is not None:
        try:
            lines.append(f"  AF: {float(row.get('final_maf')):.2e}")
        except Exception:
            lines.append(f"  AF: {row.get('final_maf')}")
    hom = row.get('mv_gnomad_hom_total')
    if hom is not None and str(hom) != 'nan':
        try:
            lines.append(f"  Healthy adult homozygous count: {int(float(hom))}")
        except Exception:
            pass

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# Per-variant debate
# ─────────────────────────────────────────────────────────────────────

def debate_variant(row: dict, llm: LLMClient, mode: str = "default") -> dict[str, Any]:
    """Run the three-agent debate on one variant. Returns structured dict.

    mode = "default" → original blind v1 prompt.
    mode = "v3open"  → v3-OPEN, allows prior LLM knowledge of public DBs.
    mode = "mave"    → v3-OPEN + judge outputs `p_pathogenic` ∈ [0, 1] for
                       continuous benchmarking against wet-lab MAVE scores.
    """
    evidence = format_evidence(row)

    if mode == "default":
        p_sys, d_sys, j_sys = PROSECUTOR_SYSTEM, DEFENDER_SYSTEM, JUDGE_SYSTEM
    elif mode == "v3open":
        p_sys, d_sys, j_sys = PROSECUTOR_SYSTEM_V3OPEN, DEFENDER_SYSTEM_V3OPEN, JUDGE_SYSTEM_V3OPEN
    elif mode == "mave":
        p_sys, d_sys, j_sys = PROSECUTOR_SYSTEM_V3OPEN, DEFENDER_SYSTEM_V3OPEN, JUDGE_SYSTEM_MAVE
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    prosecutor = llm.call_json(
        system=p_sys,
        user=f"EVIDENCE:\n{evidence}\n\nArgue for pathogenic classification.",
        max_tokens=600,
    )
    defender = llm.call_json(
        system=d_sys,
        user=f"EVIDENCE:\n{evidence}\n\nArgue for benign classification.",
        max_tokens=600,
    )
    judge_user = (
        f"EVIDENCE:\n{evidence}\n\n"
        f"PROSECUTOR ARGUMENT:\n{json.dumps(prosecutor, ensure_ascii=False)}\n\n"
        f"DEFENDER ARGUMENT:\n{json.dumps(defender, ensure_ascii=False)}\n\n"
        f"Weigh both sides + raw evidence. Issue final classification."
    )
    judge = llm.call_json(
        system=j_sys,
        user=judge_user,
        max_tokens=800,
    )

    return {
        "variant": {
            "gene": row.get("gene"),
            "protein_change": row.get("protein_change"),
            "aa_pos": int(row.get("aa_pos")) if row.get("aa_pos") is not None else None,
            "y_label": int(row["y"]) if row.get("y") is not None and str(row.get("y")) != "nan" else None,
            "step2_class": row.get("preliminary_class"),
            "step2_net_pts": int(row.get("net_pts", 0)),
        },
        "prosecutor": prosecutor,
        "defender": defender,
        "judge": judge,
    }
