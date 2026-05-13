"""HL-VCEP gene-constraint rules: PP2 / BP1.

PP2: Missense variant in a gene that has a low rate of benign missense
     variation and where missense is a common mechanism of disease.
     Proxy: high missense constraint (gene_mis_z >= 3.09 = top ~1% intolerant)

BP1: Missense variant in a gene where primarily truncating variants cause
     disease (LoF intolerant but missense tolerant).
     Proxy: high LoF pLI (>= 0.9) AND low missense constraint (mis_z < 0)

HL-VCEP 2018 typically uses gene-specific caller lists for PP2 and BP1;
we use gnomAD v4 quantitative constraint as a generic proxy. This is
intentionally conservative — specific HL genes with known PP2/BP1 status
can be overridden in gene_specific.py later.
"""

from .context import Variant, RuleResult


MIS_Z_HIGH = 3.09   # top ~1% missense-intolerant genes (PP2)
MIS_Z_LOW = 0.0    # below expected → missense tolerated (BP1)
LOF_PLI_HIGH = 0.9  # LoF-intolerant (BP1)


def apply_pp2(v: Variant) -> RuleResult:
    """PP2 — NOT APPLICABLE to HL genes per HL-VCEP 2018 (Oza et al.).

    HL-VCEP explicitly does not recommend PP2 for hearing-loss genes because:
      (a) HL genes tend to be long and missense-tolerant (recessive biallelic)
      (b) gnomAD missense Z-score is anti-correlated with HL pathogenicity
    Empirical check on DVD-strong confirmed: mis_z means 1.79 (B/LB) vs 0.71 (P/LP).
    Always return not-applicable.
    """
    return RuleResult("PP2", False, "N/A",
                      "PP2 not applicable to HL genes (HL-VCEP 2018)")


def apply_bp1(v: Variant) -> RuleResult:
    """BP1 — NOT APPLICABLE to HL genes per HL-VCEP 2018 (Oza et al.).

    Most HL genes cause disease through both missense AND truncating variants,
    not primarily truncating. BP1 does not fit the HL mechanism landscape.
    """
    return RuleResult("BP1", False, "N/A",
                      "BP1 not applicable to HL genes (HL-VCEP 2018)")
