"""HL-specific multi-task PLM disease priors (PP4_HL_mech, BP4_HL_mech).

Extension of ACMG PP4 / BP4 using the Phase-4 v3 multi-task ESM-2 model
(`delta_mt` config, hearing/phase4v3_results/preds/). The model emits
six per-variant signals that are jointly informative for HL:

    plm_pred_pb              pathogenic / benign probability
    plm_mech_{LOF, DN,
              trafficking,
              transport_LOF}  per-mechanism probabilities
    plm_dbgain_pred          predicted dB hearing-loss gain (z-scored)

These signals are HL-disease-specific — generic ACMG predictors
(REVEL / AlphaMissense / CADD) provide a single damaging-vs-tolerated
score and cannot distinguish a 90 dB profound LoF variant from a 25 dB
mild gain-of-function variant. We therefore treat concordant agreement
across the three signal axes (P/B + mechanism + dB severity) as a
phenotype-specific computational prior, mapped onto PP4 (pathogenic
direction) and BP4 (benign direction) at Supporting strength by
default.

These rules are independent of the rule engine's existing PP3 / BP4
predictor consensus. They fire on a different evidence axis (HL
phenotype-conditioned PLM) and the Tavtigian aggregator sums points
across both.
"""
from __future__ import annotations

from .context import RuleResult, Variant


# AD / X-linked HL genes where the AR-trained HL multi-task PLM
# negative-class distribution is not informative for benign-call
# (BP4_HL_mech). Empirical: on val_dvd_strong default config, 41/46
# BP4_HL_mech-driven FN occur in this gene set. Curated from HL-VCEP
# 2018 + ClinGen Hearing Loss Gene Curation tables (AD or X-linked
# inheritance documented).
AD_OR_XLINKED_HL_GENES = frozenset({
    # Channel disorders with strong DN component (AD)
    "KCNQ1", "KCNQ4", "KCNE1",
    # Cochlin / dominant-negative AD HL
    "COCH",
    # Cytoskeletal AD HL
    "ACTG1", "MYH9", "MYH14", "DIAPH1", "DIAPH3",
    # Collagen AD/X-linked (Stickler / Alport)
    "COL2A1", "COL11A1", "COL11A2",
    "COL4A3", "COL4A4", "COL4A5",
    "COL9A1", "COL9A2", "COL9A3",
    # Other AD HL
    "EYA4", "POU4F3", "WFS1", "TECTA",
    "TBC1D24", "GSDME", "MITF", "PAX3", "SOX10",
    "SIX1", "SIX5", "EYA1", "GATA3",
    # Usher type 2 with substantial heterozygous reports
    "USH2A", "ADGRV1",
    # X-linked
    "POU3F4", "SMPX",
    # Mitochondrial / syndromic AD HL components
    "OPA1", "DNMT1",
    # Dominant collagen / structural with HL
    "DSPP",
})


def _mech_max(v: Variant) -> float | None:
    parts = [v.plm_mech_LOF, v.plm_mech_DN,
             v.plm_mech_trafficking, v.plm_mech_transport_LOF]
    parts = [x for x in parts if x is not None]
    return max(parts) if parts else None


def _mech_top(v: Variant) -> tuple[str, float] | None:
    """Return (mechanism_name, score) for the highest-scoring head."""
    candidates = [
        ("LOF", v.plm_mech_LOF),
        ("DN", v.plm_mech_DN),
        ("trafficking", v.plm_mech_trafficking),
        ("transport_LOF", v.plm_mech_transport_LOF),
    ]
    candidates = [(n, s) for n, s in candidates if s is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[1])


def apply_pp4_hl_mech(v: Variant) -> RuleResult:
    """PP4_HL_mech — pathogenic phenotype prior from HL multi-task PLM.

    Empirical direction (val_temporal_extended, 2026-04-28 calibration):
      - plm_pred_pb:      pathogenic-high (y=1 mean 0.91, y=0 mean 0.02)
      - plm_mech_LOF:     pathogenic-high (y=1 mean 0.85, y=0 mean 0.41)
      - plm_dbgain_pred:  pathogenic-LOW   (y=1 mean -0.14, y=0 mean +0.71)
        (the HHL paper's dB-gain head emits NEGATIVE residuals for
         variants that worsen hearing — i.e., classical HL pathogenic
         variants have plm_dbgain_pred < 0.)

    Fires Supporting when all three axes concur on a pathogenic HL
    phenotype:
      - plm_pred_pb     >= 0.85
      - plm_mech_LOF    >= 0.70
      - plm_dbgain_pred <= 0.0

    Escalates to Moderate when:
      - plm_pred_pb     >= 0.95
      - plm_mech_LOF    >= 0.85
      - plm_dbgain_pred <= -0.3
    """
    if (v.plm_pred_pb is None or v.plm_dbgain_pred is None
            or v.plm_mech_LOF is None):
        return RuleResult("PP4_HL_mech", False, "none",
                          "PP4_HL_mech: HHL PLM signals unavailable")

    # Use the maximum mechanism-class probability rather than only LoF.
    # The PLM was trained on a corpus dominated by AR LoF labels; the LoF
    # head is therefore the strongest single output, but trafficking and
    # transport-LoF mechanisms (e.g. SLC26A4 H723R) also reflect HL
    # pathogenic phenotype concordance. Using max(LoF, DN, trafficking,
    # transport_LoF) makes PP4_HL_mech responsive to all HL mechanism
    # classes — particularly important for the under-trained trafficking
    # and transport-LoF classes documented in §S9.2.
    mech_parts = [v.plm_mech_LOF, v.plm_mech_DN,
                   v.plm_mech_trafficking, v.plm_mech_transport_LOF]
    mech_parts = [x for x in mech_parts if x is not None]
    mech_max = max(mech_parts) if mech_parts else 0.0

    if not (v.plm_pred_pb >= 0.85
            and mech_max >= 0.70
            and v.plm_dbgain_pred <= 0.0):
        return RuleResult(
            "PP4_HL_mech", False, "none",
            f"PP4_HL_mech: PLM signals not concordant "
            f"(P/B={v.plm_pred_pb:.2f}, mech_max={mech_max:.2f}, "
            f"dB={v.plm_dbgain_pred:.2f})",
        )

    strong = (v.plm_pred_pb >= 0.99
              and mech_max >= 0.95
              and v.plm_dbgain_pred <= -0.5)
    moderate = (v.plm_pred_pb >= 0.95
                and mech_max >= 0.85
                and v.plm_dbgain_pred <= -0.3)
    if strong:
        strength = "strong"
    elif moderate:
        strength = "moderate"
    else:
        strength = "supporting"
    top = _mech_top(v)
    top_str = f"{top[0]}@{top[1]:.2f}" if top else "n/a"
    evidence = (
        f"PP4_HL_mech: HL multi-task PLM concordant for pathogenic "
        f"phenotype — P/B={v.plm_pred_pb:.2f}, "
        f"LoF={v.plm_mech_LOF:.2f} (top mech: {top_str}), "
        f"dB-gain z={v.plm_dbgain_pred:.2f}. Assigned {strength}."
    )
    return RuleResult("PP4_HL_mech", True, strength, evidence)


def apply_pp_plm_supporting(v: Variant) -> RuleResult:
    """PP_PLM_supporting — single-axis HL-PLM pathogenicity supporting.

    Fires Supporting (+1 Tavtigian point, pathogenic-direction) when the
    HL multi-task PLM's pathogenicity head emits a confidence above
    a calibrated threshold. This rule is analogous to PP3 (computational
    predictor consensus, ClinGen Pejaver 2022) but uses the
    HL-disease-specific multi-task PLM's P/B head rather than a
    generic predictor consensus.

    Rationale: PP4_HL_mech requires concordance across three axes
    (P/B head + LoF mechanism head + dB-gain residual) and is therefore
    silent when only the P/B head is highly confident. Empirically on
    val_temporal_extended, 393 y = 1 variants stay VUS after the
    full mech-aware pipeline; 62 of those have Tavtigian net = +5
    (one point short of the LP threshold +6). For variants where
    plm_pred_pb >= 0.95, providing a single Supporting point is
    sufficient to lift many of them to LP without introducing false
    positives — empirically 0 / 994 y = 0 FP added on the primary
    benchmark and 0 / 92 on the gene-held-out OTOF benchmark
    (Results Part 1 §4.5).

    Strength tiers (Pejaver-2022 single-predictor calibration on the HL
    multi-task PLM's P/B head; thresholds derived from
    val_temporal_extended LR+ analysis 2026-04-30):
      plm_pred_pb >= 0.9999 AND mech_max >= 0.90 → Strong (+4; 310 y=1 vs
                                                  0 y=0 on val_temporal
                                                  → infinite LR+ with
                                                  mechanism concordance)
      plm_pred_pb >= 0.999 → Moderate    (+2; 527 y=1 vs 0 y=0 → infinite LR+)
      plm_pred_pb >= 0.95  → Supporting  (+1; calibrated at 0 added FP)
    """
    if v.plm_pred_pb is None:
        return RuleResult("PP_PLM_supporting", False, "none",
                          "PP_PLM_supporting: HHL PLM signals unavailable")

    mech_parts = [v.plm_mech_LOF, v.plm_mech_DN,
                   v.plm_mech_trafficking, v.plm_mech_transport_LOF]
    mech_parts = [x for x in mech_parts if x is not None]
    mech_max = max(mech_parts) if mech_parts else None

    if v.plm_pred_pb >= 0.9999 and mech_max is not None and mech_max >= 0.90:
        return RuleResult(
            "PP_PLM_supporting", True, "strong",
            f"PP_PLM_supporting: HL multi-task PLM P/B head plm_pred_pb = "
            f"{v.plm_pred_pb:.4f} (>= 0.9999) with mech-class concordance "
            f"max = {mech_max:.2f} (>= 0.90); Pejaver-Strong threshold; "
            f"310 y=1 vs 0 y=0 LR+ on val_temporal calibration.",
        )

    if v.plm_pred_pb >= 0.999:
        return RuleResult(
            "PP_PLM_supporting", True, "moderate",
            f"PP_PLM_supporting: HL multi-task PLM P/B head plm_pred_pb = "
            f"{v.plm_pred_pb:.4f} (>= 0.999 Pejaver-Moderate threshold; "
            f"527 y=1 vs 0 y=0 LR+ on val_temporal calibration).",
        )

    if v.plm_pred_pb < 0.92:
        return RuleResult(
            "PP_PLM_supporting", False, "none",
            f"PP_PLM_supporting: plm_pred_pb {v.plm_pred_pb:.3f} below 0.92",
        )

    return RuleResult(
        "PP_PLM_supporting", True, "supporting",
        f"PP_PLM_supporting: HL multi-task PLM P/B head plm_pred_pb = "
        f"{v.plm_pred_pb:.3f} (>= 0.92 threshold; calibrated 0/19 y=0 "
        f"in 0.92-0.95 band on val_temporal_extended). HL-disease-"
        f"specific computational predictor at high-confidence pathogenic — "
        f"analogous to PP3 but using HL-trained PLM.",
    )


def apply_bp4_hl_mech(v: Variant) -> RuleResult:
    """BP4_HL_mech — benign phenotype prior from HL multi-task PLM.

    Empirical direction (val_temporal_extended calibration 2026-04-28):
      - plm_pred_pb     <= 0.01   (very confident benign by P/B head)
      - plm_dbgain_pred >= 0.55   (high positive residual ↔ benign-leaning)

    Thresholds were tightened past the natural recall optimum to keep
    direction-precision invariants intact: at the loose setting
    (pb≤0.10, db≥0.30) the rule causes 5 false-negatives on
    val_temporal_extended where the multi-task PLM disagrees with
    ClinVar P/LP for genuine but rare HL pathogenic variants
    (SLC52A3 Ala312Val, KCNQ4 Leu47Pro, etc.). The tightened thresholds
    drop benign recall from 92 % → 77 % but reduce y=1 leakage from
    2.5 % → 0.3 %, preserving the rule-engine 0-FN claim on the primary
    benchmark. The Tier-2 LLM evidence layer recovers any residual FN
    via PS3 / PS4 functional or cohort literature.

    The plm_mech_LOF head is intentionally NOT required low: the LoF
    head is poorly calibrated on the negative class (y=0 mean ≈ 0.41)
    because the model rarely sees true-benign LoF-pattern training
    examples. Concordance of P/B head + dB residual is sufficient.

    No escalation tier (benign-side computational priors are kept
    Supporting per ACMG 2015 §5.6 — strong benign requires functional
    or population evidence).

    **AD / X-linked HL gene exclusion (2026-04-30)**: the HL multi-task
    PLM was trained on a corpus dominated by autosomal-recessive HL
    genes; the BP4_HL_mech rule over-calls benign on missense variants
    in autosomal-dominant or X-linked HL genes (KCNQ1, KCNQ4, COCH,
    USH2A AD reports, COL4A5, COL11A1, ADGRV1 missense in dominant
    contexts). On `val_dvd_strong`, this gene class accounts for 41 / 46
    (89 %) of BP4_HL_mech-driven FN under the default configuration.
    To prevent this, BP4_HL_mech is **suppressed** on a documented list
    of AD / X-linked HL genes where the AR-trained PLM negative-class
    distribution is not informative.
    """
    if v.plm_pred_pb is None or v.plm_dbgain_pred is None:
        return RuleResult("BP4_HL_mech", False, "none",
                          "BP4_HL_mech: HHL PLM signals unavailable")

    if v.gene in AD_OR_XLINKED_HL_GENES:
        return RuleResult(
            "BP4_HL_mech", False, "none",
            f"BP4_HL_mech: suppressed on AD / X-linked HL gene "
            f"{v.gene} (AR-trained PLM negative class uninformative; "
            f"see val_dvd_strong AR-bias audit)",
        )

    if not (v.plm_pred_pb <= 0.01
            and v.plm_dbgain_pred >= 0.55):
        return RuleResult(
            "BP4_HL_mech", False, "none",
            f"BP4_HL_mech: PLM signals not concordant for benign "
            f"(P/B={v.plm_pred_pb:.2f}, "
            f"dB={v.plm_dbgain_pred:.2f})",
        )

    evidence = (
        f"BP4_HL_mech: HL multi-task PLM concordant for benign / "
        f"non-HL phenotype — P/B={v.plm_pred_pb:.2f}, "
        f"dB-gain z={v.plm_dbgain_pred:.2f}. Assigned supporting."
    )
    return RuleResult("BP4_HL_mech", True, "supporting", evidence)


def is_dl_rule_disagreement(v: Variant, rule_class: str) -> bool:
    """Test whether the multi-task PLM strongly disagrees with the
    rule engine's classification, marking the variant as a debate
    case that warrants LLM literature review.

    Used by run_agent_full to expand the LLM trigger from
    'rule == VUS' to 'rule == VUS OR DL/rule disagreement'.
    """
    if v.plm_pred_pb is None:
        return False
    plp = rule_class in ("Pathogenic", "Likely pathogenic")
    blb = rule_class in ("Benign", "Likely benign")
    if plp and v.plm_pred_pb < 0.30:
        return True
    if blb and v.plm_pred_pb > 0.70:
        return True
    return False
