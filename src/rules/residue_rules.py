"""HL-VCEP residue-based rules: PS1 / PM5.

PS1: Same amino acid change as a previously-established P/LP variant
     (from a different DNA change).
PM5: Novel missense change at a residue where a different P/LP missense
     has been classified (DIFFERENT amino acid change).
PM5_Strong: >= 2 different P/LP at the same residue.

Both flags are pre-computed in step1_enrich step_ps1_pm5() with leakage control
(target variant itself is excluded from the reference set).
"""

from .context import Variant, RuleResult


def apply_ps1(v: Variant) -> RuleResult:
    # Audit note (2026-04-24): PS1 is effectively a no-op in the current
    # pipeline because the ClinVar HHL reference (clinvar_hhl_all.csv) is
    # keyed one-VariationID-per-(gene, protein_change, aa_pos) with no
    # HGVS-c (DNA-change) column. ACMG PS1 requires "same AA change but
    # different DNA change", which cannot be determined without the
    # underlying nucleotide-level HGVS. PS1 is therefore retained in the
    # rule set for completeness but is expected to fire at rate ≈ 0; its
    # evidence contribution is effectively subsumed by PM5_Strong (≥ 2
    # different P/LP missense at same residue). A future enrichment
    # rebuild that propagates HGVS.c will allow a valid PS1 implementation.
    if v.ps1:
        return RuleResult("PS1", True, "strong",
                          "same amino-acid change as previously-classified P/LP "
                          "variant with differing VariationID (ClinVar HHL reference)")
    return RuleResult("PS1", False, "none",
                      "PS1 inapplicable: ClinVar HHL reference lacks HGVS-c "
                      "information required to distinguish alternative "
                      "nucleotide changes (see residue_rules.py audit note)")


def apply_pm5(v: Variant) -> RuleResult:
    # ACMG/AMP 2015 (Richards et al. §3.2.3) and HL-VCEP 2018: PM5 must be
    # subsumed when PS1 fires at the same residue — the identical-AA
    # evidence (PS1) already captures the strongest prior-classification
    # information and counting both would double-count.
    if v.ps1:
        return RuleResult("PM5", False, "none",
                          "subsumed by PS1 (identical-AA prior P/LP "
                          "evidence at same residue supersedes PM5)")
    if v.pm5_strong:
        return RuleResult("PM5", True, "strong",
                          "≥2 different P/LP missense at same residue "
                          "(mutational hotspot — PM5_Strong)")
    if v.pm5:
        return RuleResult("PM5", True, "moderate",
                          "novel missense change at residue with prior P/LP "
                          "(different amino-acid change)")
    return RuleResult("PM5", False, "none",
                      "no other P/LP missense at same residue")
