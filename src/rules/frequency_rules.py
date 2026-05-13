from __future__ import annotations
"""HL-VCEP frequency-based rules: BA1, BS1, PM2.

References:
- Oza et al. Hum Mutat 2018 — HL-VCEP 2018 specifications
"""

from .context import Variant, RuleResult
from .gene_inheritance import get_frequency_thresholds, inheritance_of


# HL-VCEP 2018 (Oza et al.) thresholds. AR default; gene-specific overrides
# for AD / X-linked / mitochondrial applied via gene_inheritance.
BA1_THRESHOLD = 0.005      # AR default — overridden per gene below
BS1_THRESHOLD = 0.003      # AR default
PM2_THRESHOLD = 0.00002    # AR default (stricter than Oza 2018 0.00007;
                           # empirically lower FP rate on DVD validation)


def apply_ba1(v: Variant, threshold: float = None) -> RuleResult:
    """BA1: gnomAD AF > threshold → stand-alone benign.

    Uses gene-specific threshold per HL-VCEP 2018 inheritance pattern if
    `threshold` not provided.
    """
    if threshold is None:
        threshold = get_frequency_thresholds(v.gene)["BA1"]
    if v.gnomad_af is None:
        return RuleResult("BA1", False, "none", "gnomAD AF not available")
    if v.gnomad_af > threshold:
        inh = inheritance_of(v.gene)
        return RuleResult("BA1", True, "stand_alone",
                          f"gnomAD AF {v.gnomad_af:.6f} > {threshold} "
                          f"({inh} threshold)")
    return RuleResult("BA1", False, "none",
                      f"gnomAD AF {v.gnomad_af:.6f} not above BA1 threshold")


def apply_bs1(v: Variant, threshold: float = None) -> RuleResult:
    """BS1: gnomAD AF > threshold → strong benign."""
    if threshold is None:
        threshold = get_frequency_thresholds(v.gene)["BS1"]
    if v.gnomad_af is None:
        return RuleResult("BS1", False, "none", "gnomAD AF not available")
    if v.gnomad_af > threshold:
        inh = inheritance_of(v.gene)
        return RuleResult("BS1", True, "strong",
                          f"gnomAD AF {v.gnomad_af:.6f} > {threshold} "
                          f"({inh} threshold)")
    return RuleResult("BS1", False, "none",
                      f"gnomAD AF {v.gnomad_af:.6f} below BS1 threshold")


def apply_pm2_supporting(v: Variant, threshold: float = None) -> RuleResult:
    """PM2: rarity in gnomAD.

    Strength assignment per ClinGen SVI 2024 update:
      - PM2 Moderate when truly absent (MAF == 0 or no gnomAD record)
      - PM2 Supporting when MAF < threshold but > 0
    Earlier ACMG 2015 default was Strong; SVI downgraded to Supporting in 2018,
    then re-allowed Moderate for "absent" cases in 2024 to recover the
    discrimination lost by Supporting-only treatment.
    """
    if threshold is None:
        threshold = get_frequency_thresholds(v.gene)["PM2"]
    inh = inheritance_of(v.gene)

    if v.gnomad_af is None:
        return RuleResult("PM2_Supporting", True, "moderate",
                          f"variant absent from gnomAD (no record); "
                          f"PM2_Moderate per SVI 2024 absent-from-population rule")
    if v.gnomad_af == 0:
        return RuleResult("PM2_Supporting", True, "moderate",
                          f"gnomAD AF == 0 (truly absent); "
                          f"PM2_Moderate per SVI 2024")
    if v.gnomad_af < threshold:
        return RuleResult("PM2_Supporting", True, "supporting",
                          f"gnomAD AF {v.gnomad_af:.6f} < {threshold} "
                          f"({inh} threshold)")
    return RuleResult("PM2_Supporting", False, "none",
                      f"gnomAD AF {v.gnomad_af:.6f} not sufficiently rare")


def apply_bs2(v: Variant) -> RuleResult:
    """BS2: Observed in healthy adult homozygous individual for recessive HL.

    Strength assignment:
      - hom_total >= 2 in gnomAD (AR/XLR genes only) → BS2 Strong
      - hom_total == 1 in gnomAD (AR/XLR genes only) → BS2 Supporting
      - hom_total == 0 or None → BS2 not triggered
      - AD / mtDNA / unknown inheritance: BS2 not applicable here
        (would need het count threshold + clinical context)

    Note: gnomAD is "healthy adult population" — observing homozygous
    carriers there for a fully-penetrant recessive disease is strong
    evidence the variant is benign. We require AR or XLR inheritance.
    """
    inh = inheritance_of(v.gene)
    if inh not in ("AR", "XLR"):
        return RuleResult(
            "BS2", False, "none",
            f"BS2 not applicable for {inh} inheritance (gene {v.gene})"
        )
    hom = v.gnomad_hom_total
    if hom is None:
        return RuleResult(
            "BS2", False, "none",
            "gnomAD homozygous count not available"
        )
    if hom >= 2:
        return RuleResult(
            "BS2", True, "strong",
            f"gnomAD healthy hom count = {hom} ≥ 2 ({inh} HL gene); "
            f"strong evidence variant is benign"
        )
    if hom == 1:
        return RuleResult(
            "BS2", True, "supporting",
            f"gnomAD healthy hom count = 1 ({inh} HL gene); "
            f"supporting benign (single hom may be late-onset / "
            f"incomplete penetrance — supporting only)"
        )
    return RuleResult(
        "BS2", False, "none",
        f"gnomAD healthy hom count = 0 ({inh} HL gene)"
    )


def apply_frequency_rules(v: Variant) -> list[RuleResult]:
    """Apply BA1 / BS1 / BS2 / PM2 with mutual-exclusion logic.

    - If BA1 triggered, BS1 is subsumed (don't double count)
    - BS2 fires independently of BA1/BS1 (different evidence type)
    - PM2 only applies when variant is rare (mutually exclusive with BA1/BS1)
    """
    results = []

    ba1 = apply_ba1(v)
    results.append(ba1)

    if not ba1.triggered:
        bs1 = apply_bs1(v)
        results.append(bs1)
    else:
        results.append(RuleResult("BS1", False, "none", "subsumed by BA1"))

    # BS2 (homozygous in healthy) — independent of AF rules
    results.append(apply_bs2(v))

    # PM2 only if variant is rare (not flagged as benign by BA1/BS1)
    bs1_or_ba1_fired = ba1.triggered or results[1].triggered
    if not bs1_or_ba1_fired:
        results.append(apply_pm2_supporting(v))
    else:
        results.append(RuleResult("PM2_Supporting", False, "none",
                                  "variant is not rare, PM2 not applicable"))

    return results
