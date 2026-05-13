"""Combine Tier 1 (deterministic mechanism lookup) + Tier 2 (LLM retrieval)
into final PS3/BS3 evidence for a variant.

Decision hierarchy:
  1. Tier 1 hit  → use Tier 1 directly (no LLM cost)
  2. Tier 1 miss → run Tier 2 (retrieve literature + Brnich LLM eval)
  3. Tier 2 miss → return (PS3=none, BS3=none)

Returns (ps3_result, bs3_result, metadata).
"""

from __future__ import annotations
import os
import time
from typing import Optional

from src.rules.context import Variant, RuleResult
from src.rules.mechanism_lookup import apply_mechanism_ps3_bs3
from src.agent.literature_retriever import retrieve_literature, format_for_llm
from src.agent.brnich import evaluate_brnich, evaluate_brnich_ensemble
from src.agent.llm_client import LLMClient


def _strength_from_llm(s: str) -> str:
    """Map LLM output to engine strength vocabulary."""
    s = (s or "").lower().strip()
    if s in ("very_strong", "verystrong", "very strong"):
        return "very_strong"
    if s == "strong":
        return "strong"
    if s == "moderate":
        return "moderate"
    if s == "supporting":
        return "supporting"
    return "none"


_STRENGTH_RANK = {"none": 0, "supporting": 1, "moderate": 2,
                  "strong": 3, "very_strong": 4}


# Note (2026-04-24 audit): an earlier implementation of this module applied
# a "concordance-elevation" bonus when PS3 and PS4 both fired. That rule was
# cited as "Brnich 2019 §3.5". On re-reading the Brnich et al. 2019 paper,
# the "Stacking evidence" section (the paper does not use §-numbering) only
# discusses concordance of multiple *functional* assay results (within PS3),
# not PS3+PS4 cross-category concordance. Further, the paper warns against
# elevating strength from concordant assays due to double-counting risk.
# The concordance-elevation rule is therefore REMOVED here. PS3 and PS4 are
# aggregated additively per the Tavtigian 2020 point system (§Methods 4).


import re as _re

# Label-leakage phrases that should NEVER appear in LLM rationale.
# If matched, the rationale is stripped to remove the sentence and metadata
# flag `label_leak_suspected=True` is set so downstream code can demote
# strength or surface the leak.
_LABEL_LEAK_PATTERNS = [
    r"ClinVar\s+(?:classif|reports|submission)",
    r"classified\s+(?:as\s+)?(?:Likely\s+)?Pathogenic\s+in\s+ClinVar",
    r"HGMD",
    r"\bDM\b\s+(?:in\s+)?HGMD",
    r"ClinGen\s+curation",
    r"submitted\s+to\s+ClinVar\s+as",
]
_LABEL_LEAK_RE = _re.compile("|".join(_LABEL_LEAK_PATTERNS), flags=_re.IGNORECASE)


def _sanitise_rationale(text: str) -> tuple[str, bool]:
    """Strip sentences containing label-leakage phrases from rationale.
    Returns (clean_text, leaked_flag)."""
    if not text:
        return text, False
    sentences = _re.split(r"(?<=[.!?])\s+", text)
    clean = [s for s in sentences if not _LABEL_LEAK_RE.search(s)]
    leaked = len(clean) < len(sentences)
    return " ".join(clean).strip(), leaked


def get_ps3_bs3_ps4_evidence(v: Variant,
                             llm_client: Optional[LLMClient] = None,
                             enable_llm: bool = True,
                             max_pmids: int = 4,
                             verbose: bool = False,
                             use_ensemble: Optional[bool] = None,
                             maxdate: Optional[str] = None) -> tuple[RuleResult, RuleResult, RuleResult, dict]:
    """Get PS3 / BS3 / PS4 evidence for a variant.

    Args:
        v:             Variant dataclass
        llm_client:    shared LLMClient (created if None)
        enable_llm:    if False, only Tier 1 is consulted
        max_pmids:     up to N PMIDs fetched for Tier 2 (default 4 —
                       reduced from 5 in cost-trim 2026-04-28)
        verbose:       print per-step logs
        use_ensemble:  if True, run dual-prompt ensemble (V1+V2,
                       max-rank). If False, run V2 (broadened) only.
                       If None (default), read env var
                       BRNICH_ENSEMBLE ('1'/'true' → True, else False).
                       V2-only is ~50% cheaper at the cost of ~1-2 pp
                       recall vs ensemble; pilot rationale lives in
                       brnich.evaluate_brnich_ensemble docstring.

    Returns:
        (ps3_result, bs3_result, ps4_result, metadata_dict)
    """
    metadata = {"tier": "none", "retrieval_time_s": 0.0, "llm_time_s": 0.0,
                "pmids_used": [], "ensemble": use_ensemble}

    # ── Tier 1: deterministic mechanism_labels lookup (PS3/BS3 only) ──
    t1_ps3, t1_bs3 = apply_mechanism_ps3_bs3(v)
    t1_ps4_none = RuleResult("PS4", False, "none", "Tier 1 does not cover PS4")
    if t1_ps3.triggered or t1_bs3.triggered:
        metadata["tier"] = "1"
        if verbose:
            print(f"    Tier 1 hit: PS3={t1_ps3.triggered}/{t1_ps3.strength} "
                  f"BS3={t1_bs3.triggered}/{t1_bs3.strength}")
        return (t1_ps3, t1_bs3, t1_ps4_none, metadata)

    # ── Tier 2: LLM literature evaluation ──
    if not enable_llm:
        return (t1_ps3, t1_bs3, t1_ps4_none, metadata)

    t_start = time.time()
    try:
        records = retrieve_literature(
            gene=v.gene, protein_change=v.protein_change,
            max_pmids=max_pmids, verbose=False,
            maxdate=maxdate,
        )
    except Exception as e:
        if verbose:
            print(f"    Retrieval error: {e}")
        return (t1_ps3, t1_bs3, t1_ps4_none, metadata)
    metadata["retrieval_time_s"] = round(time.time() - t_start, 2)
    metadata["pmids_used"] = [r["pmid"] for r in records]

    if not records:
        if verbose:
            print(f"    Tier 2: no literature found")
        return (t1_ps3, t1_bs3, t1_ps4_none, metadata)

    lit = format_for_llm(records)

    if llm_client is None:
        llm_client = LLMClient()
    if use_ensemble is None:
        use_ensemble = os.environ.get("BRNICH_ENSEMBLE", "").lower() in ("1", "true", "yes")
    metadata["ensemble"] = use_ensemble

    # Pull HL multi-task PLM mechanism probabilities and pass them as
    # context to the LLM evaluator (mechanism-aware Brnich). The LLM
    # uses the predicted top mechanism to focus on assays appropriate
    # to that mechanism (e.g. trafficking → surface-expression assays;
    # transport-LoF → ratiometric anion exchange; DN → trans-dominance).
    mech_probs = None
    if (v.plm_mech_LOF is not None and v.plm_mech_DN is not None
            and v.plm_mech_trafficking is not None
            and v.plm_mech_transport_LOF is not None):
        mech_probs = {
            "LOF": float(v.plm_mech_LOF),
            "DN": float(v.plm_mech_DN),
            "trafficking": float(v.plm_mech_trafficking),
            "transport_LOF": float(v.plm_mech_transport_LOF),
        }
        metadata["mech_probs"] = mech_probs
        # Apply structural / domain-aware mechanism fallback (Suppl §S10).
        # Overrides the PLM head on under-trained classes (SLC26A4
        # trafficking / transport-LoF, KCNQ1 LoF/DN ambiguity, collagen
        # Gly-X-Y, Cys disulfide loss). +21.8 pp absolute mechanism
        # accuracy on N=110 multi-gene ground truth.
        from src.agent.mechanism_post_process import predict_mechanism_with_fallback
        fb_class, fb_source, fb_conf = predict_mechanism_with_fallback(
            v.gene, v.protein_change,
            v.plm_mech_LOF, v.plm_mech_DN,
            v.plm_mech_trafficking, v.plm_mech_transport_LOF,
        )
        metadata["mech_fallback_class"] = fb_class
        metadata["mech_fallback_source"] = fb_source
        metadata["mech_fallback_confidence"] = fb_conf
        # When structural fallback fires (i.e., overrides PLM), we
        # propagate its top class as the LLM's mechanism context to
        # focus literature search on the structurally-implied mechanism.
        if fb_source != "plm_head":
            # Re-shape mech_probs so the fallback class is top with
            # high confidence, while keeping PLM probabilities for context.
            mech_probs = dict(mech_probs)
            # Map fallback class names back to PLM keys
            fb_key = {"LoF": "LOF", "DN": "DN",
                      "trafficking": "trafficking",
                      "transport_LOF": "transport_LOF"}.get(fb_class, fb_class)
            # Boost the fallback class probability
            mech_probs[fb_key] = max(mech_probs.get(fb_key, 0), fb_conf)
        top_mech_name = max(mech_probs, key=mech_probs.get)
        metadata["top_mechanism"] = top_mech_name
        metadata["top_mechanism_score"] = mech_probs[top_mech_name]

    t_llm_start = time.time()
    if use_ensemble:
        llm_out = evaluate_brnich_ensemble(v.gene, v.protein_change, lit,
                                           llm_client=llm_client,
                                           mech_probs=mech_probs)
    else:
        # V2-only is the cost-economical default. Pilot showed V2
        # captures qualitative-LoF evidence that V1 misses; max-rank
        # ensemble adds modest recall (~1-2 pp) at 2× cost.
        llm_out = evaluate_brnich(v.gene, v.protein_change, lit,
                                  llm_client=llm_client,
                                  prompt_version="v2",
                                  mech_probs=mech_probs)
    metadata["llm_time_s"] = round(time.time() - t_llm_start, 2)

    if "error" in llm_out:
        if verbose:
            print(f"    LLM error: {llm_out['error']}")
        return (t1_ps3, t1_bs3, t1_ps4_none, metadata)

    ps3_str = _strength_from_llm(llm_out.get("PS3_strength", "none"))
    bs3_str = _strength_from_llm(llm_out.get("BS3_strength", "none"))
    ps4_str = _strength_from_llm(llm_out.get("PS4_strength", "none"))
    rationale_raw = llm_out.get("rationale", "")[:400]
    rationale, leaked = _sanitise_rationale(rationale_raw)
    _DEMOTE = {"very_strong": "strong", "strong": "moderate",
               "moderate": "supporting", "supporting": "none", "none": "none"}
    if leaked:
        metadata["label_leak_stripped"] = True
        # Demote strength by one rank when label-leakage was detected —
        # the LLM may have relied on circular ClinVar classification evidence.
        ps3_str = _DEMOTE[ps3_str]
        bs3_str = _DEMOTE[bs3_str]
        ps4_str = _DEMOTE[ps4_str]
    pmids_cited = llm_out.get("pmid_cited", [])
    n_probands = llm_out.get("n_probands")

    # ── Mechanism-aware DL veto on LLM PS3 over-call ─────────────────
    # When the LLM assigns PS3 strong/very_strong, check whether the HL
    # multi-task PLM agrees on (a) pathogenicity AND (b) any mechanism
    # head being elevated. The veto fires when:
    #   - plm_pred_pb < 0.50 (model thinks variant is benign-leaning), AND
    #   - max of all 4 mechanism heads < 0.30 (no concrete mechanism call)
    # This catches gene-level → variant-level generalisation errors where
    # the LLM extrapolates from a paper's general findings without
    # variant-specific functional data, AND it catches mechanism mismatch
    # (LLM gives PS3 strong on a "trafficking-evidence" basis, but
    # mechanism head says LoF) by the all-heads-low check.
    dl_vetoed = False
    if ps3_str in ("strong", "very_strong") and v.plm_pred_pb is not None:
        mech_heads = [v.plm_mech_LOF, v.plm_mech_DN,
                      v.plm_mech_trafficking, v.plm_mech_transport_LOF]
        mech_heads = [m for m in mech_heads if m is not None]
        max_mech = max(mech_heads) if mech_heads else None
        if (max_mech is not None
                and v.plm_pred_pb < 0.50
                and max_mech < 0.30):
            ps3_str = _DEMOTE[ps3_str]
            dl_vetoed = True
            metadata["dl_veto_applied"] = True
            metadata["dl_veto_signals"] = {
                "plm_pred_pb": round(float(v.plm_pred_pb), 3),
                "max_mechanism_score": round(float(max_mech), 3),
                "plm_mech_LOF": round(float(v.plm_mech_LOF or 0), 3),
                "plm_mech_DN": round(float(v.plm_mech_DN or 0), 3),
                "plm_mech_trafficking": round(float(v.plm_mech_trafficking or 0), 3),
                "plm_mech_transport_LOF": round(float(v.plm_mech_transport_LOF or 0), 3),
            }

    # Persist the full structured LLM output for downstream auditing.
    # (Earlier runs dropped these fields at row_to_result; we keep them
    # in metadata so the runner can persist them in the parquet.)
    metadata["llm_rationale"] = rationale
    metadata["llm_pmids_cited"] = list(pmids_cited)[:5]
    metadata["llm_assay_type"] = llm_out.get("assay_type")
    metadata["llm_or_or_effect_size"] = llm_out.get("or_or_effect_size")
    metadata["llm_controls_adequate"] = llm_out.get("controls_adequate")
    metadata["llm_n_replicates"] = llm_out.get("n_replicates")
    metadata["llm_n_probands"] = n_probands
    metadata["llm_label_leak_stripped"] = bool(leaked)
    metadata["llm_dl_vetoed"] = dl_vetoed

    ps3 = (RuleResult("PS3", True, ps3_str,
                      f"LLM Brnich 2019 (Tier 2): {rationale} "
                      f"[PMIDs: {', '.join(pmids_cited[:3])}]")
           if ps3_str != "none"
           else RuleResult("PS3", False, "none",
                           f"Tier 2 found no functional evidence: {rationale}"))
    bs3 = (RuleResult("BS3", True, bs3_str,
                      f"LLM Brnich 2019 (Tier 2): {rationale} "
                      f"[PMIDs: {', '.join(pmids_cited[:3])}]")
           if bs3_str != "none"
           else RuleResult("BS3", False, "none",
                           f"Tier 2 found no null-function evidence: {rationale}"))
    ps4 = (RuleResult("PS4", True, ps4_str,
                      f"LLM PS4 (Tier 2): {n_probands} unrelated probands "
                      f"reported [PMIDs: {', '.join(pmids_cited[:3])}]")
           if ps4_str != "none"
           else RuleResult("PS4", False, "none",
                           "Tier 2: no proband count in retrieved literature"))

    # Concordance-elevation removed (see note above).
    any_hit = ps3.triggered or bs3.triggered or ps4.triggered
    metadata["tier"] = "2" if any_hit else "none"
    if verbose:
        print(f"    Tier 2{' [ensemble]' if use_ensemble else ''}: "
              f"PS3={ps3.strength}  BS3={bs3.strength}  "
              f"PS4={ps4.strength}  "
              f"(retrieve {metadata['retrieval_time_s']}s, LLM {metadata['llm_time_s']}s)")
    return (ps3, bs3, ps4, metadata)


# Backwards compatibility wrapper
def get_ps3_bs3_evidence(v: Variant, **kwargs):
    """Deprecated: 3-tuple returning PS3/BS3 only. Use get_ps3_bs3_ps4_evidence."""
    ps3, bs3, ps4, meta = get_ps3_bs3_ps4_evidence(v, **kwargs)
    return (ps3, bs3, meta)
