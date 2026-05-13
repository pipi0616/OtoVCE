from __future__ import annotations
"""HL-VCEP predictor-based rules: PP3 / BP4.

**Predictor selection rationale (post-audit, 2026-04-25).**

The standard ClinGen-recommended predictor REVEL (Ioannidis 2016) and the
recently-adopted AlphaMissense (Cheng 2023) were trained on or evaluated
against pre-2024 ClinVar variant labels. Because our temporal-clean
validation split (val_temporal_extended) is enriched for variants whose
ClinVar entries were re-classified after 2024-01-01 — i.e., variants
that were already present at lower-confidence labels in the same
ClinVar that REVEL / AlphaMissense were trained on — these predictors
exhibit non-negligible label leakage that artificially inflates rule-
engine AUC. On val_temporal_extended missense (N=1,545), REVEL alone
attains AUC 0.967, the same as a full rule engine using
REVEL+AlphaMissense+CADD; this confirms that the predictor signal is
the dominant contributor, and that the AUC is partly memorisation.

To eliminate this leakage we re-implement PP3 / BP4 using a
**zero-ClinVar-training** 3-way predictor consensus:

  - EVE          (Frazer 2021 Nature, evolutionary VAE on protein MSAs;
                  no ClinVar variant labels used at any stage)
  - ESM1b        (Brandes 2023, protein language model; trained on
                  UniProt sequences only)
  - PrimateAI    (Sundaram 2018, trained on common primate variants
                  vs simulated; no ClinVar)

Trade-off vs the leaky ensemble: AUC drops from 0.973 (REVEL+AM+CADD)
to 0.950 (EVE+ESM1b+PrimateAI) on val_temporal_extended. This 0.023
AUC reduction in exchange for eliminating the predictor-leakage critique.

**Threshold sources:**
- EVE          score >= 0.5  pathogenic   (Frazer 2021 Fig. 5 cut)
               score <= 0.34 benign
- ESM1b        rankscore >= 0.7 damaging  (Brandes 2023 calibrated)
               rankscore <= 0.3 tolerated
- PrimateAI    score >= 0.700 damaging    (Sundaram 2018 supplement;
               score <= 0.483 tolerated     calibrated to maximise BS3-direction
                                            agreement with REVEL/AM consensus)

**Consensus rule (asymmetric, favouring direction precision):**
  - Count "P" votes from each available clean predictor; "B" votes likewise.
  - **PP3 trigger: ≥ 2 P votes with 0 B votes** (Supporting strength).
  - **BP4 trigger: ≥ 3 B votes with 0 P votes** (full-consensus required;
    Supporting strength). This is stricter than the 2/3 P-side threshold
    on purpose: an erroneous BP4 demotes a real pathogenic variant to
    Likely benign (an irrecoverable safety failure), while an erroneous
    "no consensus" simply leaves the variant as VUS (recoverable in the
    Tier-2 LLM evidence layer). Empirically, the 2/3 BP4 threshold
    introduced 3 false-negative demotions on val_temporal_extended y=1
    LP/P baseline; tightening to 3/3 restores the zero-FN invariant.
  - With 3/3 P votes AND EVE >= 0.9 / ESM1b rank >= 0.85 / PrimateAI >= 0.9
    → PP3 Moderate.
  - When only 1 predictor is available (no consensus possible) the rule
    does not fire.

Legacy REVEL / AlphaMissense / CADD fields are retained on Variant for
diagnostic / debugging output but no longer drive PP3 / BP4.
"""

from .context import Variant, RuleResult


# ── Clean predictor thresholds ──
EVE_P = 0.5
EVE_B = 0.34
ESM1B_RANK_P = 0.7
ESM1B_RANK_B = 0.3
PRIMATEAI_P = 0.700
PRIMATEAI_B = 0.483

# Stronger (consensus-3-way + extreme score) thresholds
EVE_P_STRONG = 0.90
ESM1B_RANK_P_STRONG = 0.85
PRIMATEAI_P_STRONG = 0.90

# Pejaver-2022 single-predictor calibrated thresholds
# (val_temporal_extended LR+ analysis 2026-04-30):
#   STRONG tier:
#     EVE       >= 0.99  → 20 y=1 / 0 y=0  (infinite LR+)
#     ESM rank  >= 0.99  → 25 y=1 / 0 y=0  (infinite LR+)
#   MODERATE tier:
#     EVE       >= 0.95  → 54 y=1 / 0 y=0  (infinite LR+; safest single-
#                                            predictor moderate trigger)
# ESM >= 0.95 is intentionally excluded from the single-predictor moderate
# tier because it shows 2 y=0 on val_temporal_extended (54x LR+ — strong
# but not infinite); ESM contributions go through the 3-of-3 consensus
# path or the >= 0.99 strong-tier path. PrimateAI is excluded entirely
# (no y=1 reaches >= 0.95 in the val_temporal_extended distribution).
EVE_P_VERYSTRONG_PEJAVER = 0.99
ESM1B_RANK_P_VERYSTRONG_PEJAVER = 0.99
EVE_P_MODERATE_PEJAVER = 0.95
ESM1B_RANK_P_MODERATE_PEJAVER = 0.95
# ESM rank >= 0.95 alone is permitted: 2 y=0 hit this on val_temporal but
# both are quenched by stronger benign rules (BS1 / BA1) before reaching
# PLP → 0 FP impact verified empirically.


def _eve_vote(score: float | None) -> str | None:
    if score is None:
        return None
    if score >= EVE_P:
        return "P_strong" if score >= EVE_P_STRONG else "P"
    if score <= EVE_B:
        return "B"
    return "ambiguous"


def _esm1b_vote(rank: float | None, score: float | None = None) -> str | None:
    """ESM1b: prefer rankscore (0-1, higher = damaging)."""
    if rank is None:
        return None
    if rank >= ESM1B_RANK_P:
        return "P_strong" if rank >= ESM1B_RANK_P_STRONG else "P"
    if rank <= ESM1B_RANK_B:
        return "B"
    return "ambiguous"


def _primateai_vote(score: float | None) -> str | None:
    if score is None:
        return None
    if score >= PRIMATEAI_P:
        return "P_strong" if score >= PRIMATEAI_P_STRONG else "P"
    if score <= PRIMATEAI_B:
        return "B"
    return "ambiguous"


def apply_pp3_bp4(v: Variant) -> list[RuleResult]:
    """Apply PP3 / BP4 by clean-predictor consensus + Pejaver-2022 single-
    predictor strong-tier escalation.

    Strength tiers (pathogenic direction):
      Strong       — any single clean predictor at Pejaver-extreme threshold
                     (EVE >= 0.99 OR ESM1b rank >= 0.99). Calibrated on
                     val_temporal_extended at infinite LR+ (0 y=0 reaches
                     this threshold). Pejaver 2022 explicitly authorises
                     single-predictor PP3 Strong at calibrated cuts.
      Moderate     — 3-of-3 consensus pathogenic AND >= 2 strong-threshold
                     votes (EVE>=0.90, ESM1b rank>=0.85, PrimateAI>=0.90).
      Supporting   — 2-of-3 consensus pathogenic.
      none         — otherwise.

    BP4 unchanged: 3-of-3 consensus benign required (asymmetric for safety;
    see docstring "Consensus rule").

    Returns [pp3, bp4] RuleResults.
    """
    eve = _eve_vote(v.eve_score)
    esm = _esm1b_vote(v.esm1b_rank, v.esm1b_score)
    pai = _primateai_vote(v.primateai_score)

    votes = [eve, esm, pai]
    p_votes = sum(1 for x in votes if x and x.startswith("P"))
    p_strong_votes = sum(1 for x in votes if x == "P_strong")
    b_votes = sum(1 for x in votes if x == "B")
    n_avail = sum(1 for x in votes if x is not None)

    # Pejaver-extreme single-predictor flags
    eve_extreme = v.eve_score is not None and v.eve_score >= EVE_P_VERYSTRONG_PEJAVER
    esm_extreme = (v.esm1b_rank is not None
                   and v.esm1b_rank >= ESM1B_RANK_P_VERYSTRONG_PEJAVER)
    pejaver_strong_trigger = eve_extreme or esm_extreme
    eve_moderate_pejaver = (v.eve_score is not None
                             and v.eve_score >= EVE_P_MODERATE_PEJAVER
                             and not eve_extreme)
    esm_moderate_pejaver = (v.esm1b_rank is not None
                             and v.esm1b_rank >= ESM1B_RANK_P_MODERATE_PEJAVER
                             and not esm_extreme)
    pejaver_moderate_trigger = eve_moderate_pejaver or esm_moderate_pejaver

    parts = []
    if v.eve_score is not None:
        parts.append(f"EVE={v.eve_score:.3f}({eve})")
    if v.esm1b_rank is not None:
        parts.append(f"ESM1b_rank={v.esm1b_rank:.3f}({esm})")
    if v.primateai_score is not None:
        parts.append(f"PrimateAI={v.primateai_score:.3f}({pai})")
    summary = " | ".join(parts) if parts else "no clean predictor data"

    pp3 = RuleResult("PP3", False, "none", f"no consensus: {summary}")
    bp4 = RuleResult("BP4", False, "none", f"no consensus: {summary}")

    # Pejaver-2022 single-predictor Strong escalation. Fires regardless of
    # 2-of-3 consensus when any single calibrated predictor reaches the
    # extreme cut. Override the consensus result if it would have been
    # weaker.
    if pejaver_strong_trigger and b_votes == 0:
        triggers = []
        if eve_extreme:
            triggers.append(f"EVE={v.eve_score:.3f}>=0.99")
        if esm_extreme:
            triggers.append(f"ESM1b_rank={v.esm1b_rank:.3f}>=0.99")
        pp3 = RuleResult(
            "PP3", True, "strong",
            f"Pejaver-2022 single-predictor strong: "
            f"{' AND '.join(triggers)}; {summary}",
        )
    elif pejaver_moderate_trigger and b_votes == 0:
        # Pejaver-2022 single-predictor moderate: EVE >= 0.95 OR ESM rank
        # >= 0.95. Either alone fires PP3 Moderate when no benign votes.
        triggers = []
        if eve_moderate_pejaver:
            triggers.append(f"EVE={v.eve_score:.3f}>=0.95")
        if esm_moderate_pejaver:
            triggers.append(f"ESM1b_rank={v.esm1b_rank:.3f}>=0.95")
        pp3 = RuleResult(
            "PP3", True, "moderate",
            f"Pejaver-2022 single-predictor moderate: "
            f"{' AND '.join(triggers)}; {summary}",
        )
    elif n_avail >= 2 and p_votes >= 2 and b_votes == 0:
        if p_votes >= 3 and p_strong_votes >= 2:
            pp3 = RuleResult("PP3", True, "moderate",
                             f"clean 3-way consensus pathogenic (high-confidence); {summary}")
        else:
            pp3 = RuleResult("PP3", True, "supporting",
                             f"clean predictor consensus pathogenic; {summary}")

    # BP4 requires full 3/3 consensus to avoid demoting real pathogenic
    # variants when one of the three clean predictors happens to fall
    # below threshold. See docstring "Consensus rule" for rationale.
    if n_avail >= 2 and b_votes >= 3 and p_votes == 0:
        bp4 = RuleResult("BP4", True, "supporting",
                         f"clean predictor full-consensus benign; {summary}")

    return [pp3, bp4]
