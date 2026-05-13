from __future__ import annotations
"""HL-VCEP structural / domain rule: PM1.

PM1: Located in a mutational hotspot and/or critical functional domain
     (e.g., active site of an enzyme, DNA-binding region of a TF).

Our proxy:
  - Variant falls inside a UniProt functional feature (Domain, Region,
    Active site, Binding site, Motif, Site)
  - Strength upgraded when it hits a precise feature (Active/Binding site)
  - Strength upgraded further if PM5_Strong also applies (known hotspot)

HL-VCEP 2018 specifies PM1_Supporting for domain residence and
PM1_Moderate when coupled with functional evidence or >=2 other P/LP
at the same residue (PM5_Strong proxy).
"""

from .context import Variant, RuleResult


# Feature types considered "precise" functional sites
PRECISE_TYPES = {"Active site", "Binding site", "Motif", "Site"}

# Descriptive region names that are NOT functional domains and should not
# trigger PM1. These include intrinsically disordered regions, sequence-level
# repeat annotations, membrane-topology descriptors, and unnamed regions.
# Derived from UniProt feature-description review on val_temporal_extended
# (§Methods 3.3); see §Discussion for rationale.
_NON_FUNCTIONAL_DESCRIPTIONS = (
    "disordered",
    "tandem repeat",
    "approximate tandem repeat",
    "cytoplasmic",
    "extracellular",
    "transmembrane",
    "helical",
    "signal peptide",
    "lumenal",
    "mitochondrial intermembrane",
    "mitochondrial matrix",
    "propeptide",
    "compositionally biased",
)


def _is_non_functional_region(domain_name: str | None) -> bool:
    """True when the UniProt feature description is a descriptive region
    (disordered, repeat, membrane-topology, unnamed) rather than a functional
    domain. PM1 should NOT fire on these."""
    if domain_name is None or not str(domain_name).strip():
        return True
    name_lc = str(domain_name).lower()
    for keyword in _NON_FUNCTIONAL_DESCRIPTIONS:
        if keyword in name_lc:
            return True
    return False


def apply_pm1(v: Variant) -> RuleResult:
    """Apply PM1 based on UniProt domain membership and residue hotspot status."""
    if not v.in_domain:
        return RuleResult("PM1", False, "none",
                          "not in annotated functional domain")

    desc = v.domain_name or "functional feature"
    ftype = v.domain_type or "Domain"

    # Exclude descriptive / low-information regions (disordered, repeats,
    # membrane topology) — these are structurally annotated but not
    # functional-site evidence for PM1.
    if _is_non_functional_region(v.domain_name):
        return RuleResult("PM1", False, "none",
                          f"feature {desc!r} is descriptive / non-functional "
                          f"(excluded from PM1)")

    # Moderate if precise site or known hotspot (PM5_Strong)
    if ftype in PRECISE_TYPES or v.pm5_strong:
        tier = "moderate"
        reason = "precise functional site" if ftype in PRECISE_TYPES else \
                 "hotspot (≥2 different P/LP at same residue)"
        return RuleResult("PM1", True, tier,
                          f"in {ftype.lower()}: {desc} — {reason}")

    # Otherwise supporting (generic domain residence)
    return RuleResult("PM1", True, "supporting",
                      f"in {ftype.lower()}: {desc}")


def apply_pm4(v: Variant) -> RuleResult:
    """PM4: Protein length changes due to in-frame indel or stop-loss
    in a non-repeat region.

    Strength: PM4 Moderate per ACMG 2015 (no SVI downgrade).

    Detection (heuristic, based on consequence label set by step1_enrich):
      - consequence == "inframe_deletion"  → PM4 fires
      - consequence == "inframe_insertion" → PM4 fires
      - consequence == "stop_loss"         → PM4 fires (extends protein)
      - else → not applicable

    Limitation: ACMG PM4 excludes in-frame indels in repeat regions
    (those are BP3, not implemented here). We do NOT have repeat-region
    annotation, so PM4 here may over-fire for indels in repeats. Document
    in paper limitations.
    """
    inframe_consequences = {"inframe_deletion", "inframe_insertion", "stop_loss"}
    if v.consequence not in inframe_consequences:
        return RuleResult(
            "PM4", False, "none",
            f"PM4 requires in-frame indel or stop-loss; "
            f"consequence={v.consequence}"
        )
    return RuleResult(
        "PM4", True, "moderate",
        f"in-frame protein length change ({v.consequence}); "
        f"PM4 Moderate per ACMG 2015"
    )


def apply_bp7(v: Variant) -> RuleResult:
    """BP7: Synonymous variant with no predicted splice impact.

    Strength: BP7 Supporting per ACMG 2015 / SVI updates.

    Simplified detection (current implementation):
      - consequence == "synonymous" → BP7 Supporting (assumed no splice impact)
      - else → not applicable

    🚨 LIMITATION: ACMG BP7 strictly requires "splicing prediction
    algorithms predict no impact to the splice consensus sequence nor
    the creation of a new splice site". We do NOT integrate a splice
    predictor (SpliceAI / dbscSNV) at present. This means:
      - BP7 over-fires for synonymous variants near splice sites that
        actually affect splicing
      - For HL panel data this is rare (<1% of synonymous), but document

    TODO: integrate SpliceAI or dbscSNV; gate BP7 firing on
    splice_score < 0.2 (SpliceAI) or ada_score < 0.6 (dbscSNV).
    """
    if v.consequence != "synonymous":
        return RuleResult(
            "BP7", False, "none",
            f"BP7 requires synonymous variant; consequence={v.consequence}"
        )
    return RuleResult(
        "BP7", True, "supporting",
        f"synonymous variant ({v.protein_change}); BP7 Supporting "
        f"(NB: no splice predictor integrated — see TODO)"
    )
