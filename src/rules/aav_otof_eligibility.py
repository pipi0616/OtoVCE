from __future__ import annotations
"""OTOF AAV gene-therapy eligibility classifier (Claim 3).

At variant level, assesses whether an OTOF missense variant is a plausible
candidate for inclusion in ongoing AAV-OTOF clinical trials
(AK-OTOF NCT05901480, DB-OTO NCT05821959, Sensorion OTOF-GT).

Clinical eligibility at the *patient* level requires biallelic OTOF variants,
severe-to-profound SNHL, age window, and imaging; those criteria are outside
the scope of a variant-level classifier. What this module does assess:

  (i)   Gene gate — only OTOF variants are considered
  (ii)  Pathogenicity — must be P/LP per HL-VCEP rule engine
  (iii) Mechanism compatibility — OTOF therapy is gene replacement, so
        loss-of-function / null-allele variants are the intended target.
        OTOF is autosomal recessive (DFNB9) with no reported dominant-negative
        alleles, so the present scaffold treats any P/LP OTOF variant as
        mechanism-compatible.
  (iv)  Location compatibility — functionally critical C2 and Fer domains
        give higher confidence that a missense variant produces a true LOF
        allele suitable for protein replacement.

Output tiers:
  AAV_eligible         — P (net_pts ≥ 10) and in a C2/Fer domain
  AAV_likely_eligible  — LP (net_pts ≥ 6) or P outside annotated domain
  AAV_uncertain        — VUS (inconclusive per rule engine)
  AAV_ineligible       — B/LB, or gene != OTOF

References:
  - Lv et al. 2024 (AK-OTOF Phase I, NEJM): bi-allelic P/LP OTOF as inclusion
  - Qi et al. 2024 (SHH trial, Lancet): dual-AAV OTOF delivery in children
  - Ahmed et al. 2023 (DB-OTO NCT05821959 design rationale)
"""

from dataclasses import dataclass
from typing import Optional


# Functionally critical OTOF domains (UniProt O00154)
#   6 C2 domains (Ca²⁺-binding, membrane-targeting, vesicle fusion)
#   FerI / FerA / FerB (Ferlin-family accessory domains)
OTOF_CRITICAL_DOMAIN_KEYWORDS = (
    "C2", "Ferlin", "Fer", "FerI", "FerA", "FerB",
)


@dataclass
class AAVEligibility:
    tier: str                    # AAV_eligible / _likely_eligible / _uncertain / _ineligible
    reason: str                  # human-readable short reason
    gene_ok: bool
    classification: str          # from rule engine
    net_pts: int
    in_critical_domain: bool
    domain_name: Optional[str]
    is_lof: bool = False         # loss-of-function: nonsense / frameshift / start-loss


def _is_critical_domain(row) -> tuple[bool, Optional[str]]:
    """Return (in_critical_domain, domain_name)."""
    name = getattr(row, "domain_name", None)
    if name is None:
        return False, None
    name_str = str(name)
    for kw in OTOF_CRITICAL_DOMAIN_KEYWORDS:
        if kw.lower() in name_str.lower():
            return True, name_str
    return False, name_str


def _is_lof_variant(row) -> bool:
    """Detect loss-of-function variants by protein-change pattern.

    Justification (OTOF-specific):
      OTOF is AR with loss-of-function as the established disease mechanism
      (Oza et al. 2018 HL-VCEP specifications; ACMG PVS1 applicable).
      Nonsense / frameshift / start-loss alleles are therefore automatic
      AAV_eligible candidates regardless of the rule engine's point total,
      because (a) they produce null otoferlin protein and (b) OTOF gene
      therapy is a replacement strategy.

    This function catches: Ter, fs, start-loss (Met1? or Met1Xxx),
    and HGVS '*' notation. It does NOT catch canonical splice variants
    (requires genomic-coordinate context, out of scope here).

    Motivation for this pattern-matched fallback:
      The upstream `consequence` column in the enriched splits currently
      labels all variants as "missense" (DVD export artifact); protein-
      change notation is the only signal currently available to
      distinguish nonsense / frameshift within these splits.
    """
    pc = str(getattr(row, "protein_change", "") or "")
    if "Ter" in pc or "*" in pc:
        return True
    if "fs" in pc:
        return True
    # Start-loss: "Met1?" / "Met1Val" / "Met1del" etc.
    # Must match position 1 exactly — "Met1325Leu" is missense at 1325.
    if pc.startswith("Met1") and len(pc) > 4 and not pc[4].isdigit():
        return True
    return False


def classify_eligibility(row, classification: str, net_pts: int) -> AAVEligibility:
    """Given a variant row + rule-engine verdict, assign an AAV eligibility tier.

    Args:
        row:             pandas row-like (needs .gene and .domain_name)
        classification:  'Pathogenic' | 'Likely pathogenic' | 'VUS' | 'Likely benign' | 'Benign'
        net_pts:         Tavtigian net points from rule engine
    """
    gene_ok = str(row.gene).upper() == "OTOF"
    in_domain, domain_name = _is_critical_domain(row) if gene_ok else (False, None)
    is_lof = _is_lof_variant(row) if gene_ok else False

    if not gene_ok:
        return AAVEligibility(
            tier="AAV_ineligible",
            reason=f"gene={row.gene} (not OTOF)",
            gene_ok=False,
            classification=classification,
            net_pts=net_pts,
            in_critical_domain=False,
            domain_name=None,
        )

    # OTOF LOF shortcut: nonsense / frameshift / start-loss → AAV_eligible
    # unless the rule engine has strong benign-direction evidence.
    if is_lof and classification not in ("Benign", "Likely benign"):
        return AAVEligibility(
            tier="AAV_eligible",
            reason=f"LOF variant (OTOF AR, PVS1-applicable): "
                   f"{row.protein_change}; gene-replacement compatible",
            gene_ok=True,
            classification=classification,
            net_pts=net_pts,
            in_critical_domain=in_domain,
            domain_name=domain_name,
            is_lof=True,
        )

    if classification in ("Benign", "Likely benign"):
        return AAVEligibility(
            tier="AAV_ineligible",
            reason=f"rule engine: {classification} (net {net_pts:+d} pts)",
            gene_ok=True,
            classification=classification,
            net_pts=net_pts,
            in_critical_domain=in_domain,
            domain_name=domain_name,
        )

    if classification == "VUS":
        return AAVEligibility(
            tier="AAV_uncertain",
            reason=f"rule engine: VUS (net {net_pts:+d} pts); "
                   f"biallelic genotype evidence + functional assay required",
            gene_ok=True,
            classification=classification,
            net_pts=net_pts,
            in_critical_domain=in_domain,
            domain_name=domain_name,
        )

    # Pathogenic or Likely pathogenic
    if classification == "Pathogenic" and in_domain:
        return AAVEligibility(
            tier="AAV_eligible",
            reason=f"Pathogenic (net +{net_pts} pts) in critical domain ({domain_name})",
            gene_ok=True,
            classification=classification,
            net_pts=net_pts,
            in_critical_domain=True,
            domain_name=domain_name,
        )

    if classification == "Pathogenic" and not in_domain:
        return AAVEligibility(
            tier="AAV_likely_eligible",
            reason=f"Pathogenic (net +{net_pts} pts) outside annotated C2/Fer domain",
            gene_ok=True,
            classification=classification,
            net_pts=net_pts,
            in_critical_domain=False,
            domain_name=domain_name,
        )

    # Likely pathogenic
    if in_domain:
        return AAVEligibility(
            tier="AAV_likely_eligible",
            reason=f"Likely pathogenic (net +{net_pts} pts) in critical domain "
                   f"({domain_name})",
            gene_ok=True,
            classification=classification,
            net_pts=net_pts,
            in_critical_domain=True,
            domain_name=domain_name,
        )

    return AAVEligibility(
        tier="AAV_likely_eligible",
        reason=f"Likely pathogenic (net +{net_pts} pts), no critical-domain annotation",
        gene_ok=True,
        classification=classification,
        net_pts=net_pts,
        in_critical_domain=False,
        domain_name=domain_name,
    )
