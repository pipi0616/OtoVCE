"""Structure / domain-aware mechanism class override for under-trained PLM
mechanism classes.

The HHL multi-task PLM mechanism head exhibits class-specific accuracy:
- LoF: 95% accurate (training-rich)
- Canonical DN (collagen Gly-X-Y, MYO7A motor): 84-100% accurate
- SLC26A4 trafficking / transport-LoF: 0-9% accurate (training-poor)
- KCNQ1 LoF/DN: 21% exact / 74% partial (intrinsic biology depends on residue
  position — pore vs cytoplasmic)

This module applies **gene + position-aware rules** to override the PLM
mechanism prediction on under-trained or position-dependent classes.

Rules are conservative — only fire when domain information is unambiguous
(e.g., Gly substitution in Gly-X-Y triplet of a collagen, deep TM residue
in SLC26A4, P-loop residue in KCNQ1).

Each rule cites:
  - Source paper / domain reference for the mechanism class
  - Confidence (high / medium / low) based on biology + literature support
"""
from __future__ import annotations
import re
from typing import Optional


def _aa1_pos_aa2(protein_change: str) -> tuple[str, int, str] | None:
    """Parse three-letter AA change like 'Gly624Asp' → ('G', 624, 'D')."""
    m = re.match(r"^([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$", protein_change)
    if not m:
        return None
    aa3to1 = {
        'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Glu':'E','Gln':'Q',
        'Gly':'G','His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F',
        'Pro':'P','Ser':'S','Thr':'T','Trp':'W','Tyr':'Y','Val':'V',
    }
    return (aa3to1.get(m.group(1)), int(m.group(2)), aa3to1.get(m.group(3)))


# ── Collagen Gly-X-Y triplet rule ──
# In collagen triple-helix domains, every 3rd residue must be Gly. Any
# Gly substitution in the helical region disrupts triple-helix folding,
# acting as DN by co-assembly with WT chains.
#
# Approximate triple-helix coordinates (UniProt domain annotation):
COLLAGEN_HELICAL = {
    "COL4A5":  (42, 1456),   # Pro X-collagenous domain
    "COL4A3":  (42, 1456),
    "COL4A4":  (42, 1486),
    "COL2A1":  (202, 1214),
    "COL11A1": (511, 1523),
    "COL11A2": (524, 1532),
    "COL9A1":  (24, 802),
    "COL9A2":  (24, 689),
    "COL9A3":  (24, 685),
}


def is_collagen_gly_xy(gene: str, protein_change: str) -> bool:
    """Glycine substitution in collagen Gly-X-Y triple helix → DN."""
    parsed = _aa1_pos_aa2(protein_change)
    if parsed is None:
        return False
    aa1, pos, _ = parsed
    if aa1 != 'G':
        return False
    if gene not in COLLAGEN_HELICAL:
        return False
    lo, hi = COLLAGEN_HELICAL[gene]
    return lo <= pos <= hi


# ── KCNQ1 P-loop pore residues ──
# KCNQ1 missense in S5–pore loop–S6 region (residues ~280–360) often
# acts as DN via tetrameric channel co-assembly with WT.
# Source: Vanoye 2018 (PMID 30571187), PDB 6V01 KCNQ1 structure.
KCNQ1_PORE = (281, 360)
# C-terminal assembly domain (589–620) → recessive LoF (subunit assembly defect)
# Source: Schmitt 2000 (PMID 10654932), Wiener 2008.
KCNQ1_C_ASSEMBLY = (589, 620)
# S4 voltage sensor (220–246)
KCNQ1_S4 = (220, 246)


def kcnq1_position_class(protein_change: str) -> str | None:
    """KCNQ1 mechanism by residue position."""
    parsed = _aa1_pos_aa2(protein_change)
    if parsed is None:
        return None
    _, pos, _ = parsed
    if KCNQ1_PORE[0] <= pos <= KCNQ1_PORE[1]:
        return "DN"
    if KCNQ1_C_ASSEMBLY[0] <= pos <= KCNQ1_C_ASSEMBLY[1]:
        return "trafficking"  # subunit assembly defect → no surface expression
    if KCNQ1_S4[0] <= pos <= KCNQ1_S4[1]:
        return "DN"  # S4 hotspots also DN per Vanoye
    return None  # fall back to PLM


# ── SLC26A4 transmembrane domains ──
# Per Wasano 2019: deep-TM missense → trafficking (ER retention typical);
# STAS domain (529–739) → transport-LoF or trafficking (mixed).
SLC26A4_TM_REGIONS = [
    (89, 105),   # TM1
    (124, 145),  # TM2
    (180, 196),  # TM3
    (216, 235),  # TM4
    (244, 264),  # TM5
    (286, 306),  # TM6
    (319, 339),  # TM7
    (358, 378),  # TM8
    (392, 412),  # TM9
    (427, 447),  # TM10
    (460, 480),  # TM11
    (495, 515),  # TM12
    (518, 528),  # TM13
]
SLC26A4_STAS = (529, 739)


def slc26a4_position_class(protein_change: str) -> str | None:
    parsed = _aa1_pos_aa2(protein_change)
    if parsed is None:
        return None
    _, pos, _ = parsed
    for lo, hi in SLC26A4_TM_REGIONS:
        if lo <= pos <= hi:
            return "trafficking"  # TM packing disruption → ER retention
    if SLC26A4_STAS[0] <= pos <= SLC26A4_STAS[1]:
        return "transport_LOF"   # STAS dimerization / regulation defect
    return None


# ── Cysteine substitutions in extracellular disulfide-stabilized domains ──
# Loss of Cys → disulfide disruption → folding/trafficking defect typical.
# Per-gene extracellular-loop coordinates (UniProt domain annotation)
# limit the rule to documented disulfide-bonded extracellular regions.
# Cys substitutions in cytoplasmic/non-disulfide regions (e.g. GJB2 C169
# in the cytoplasmic linker) are excluded — these have variable mechanism
# (LoF protomer destabilization vs. trafficking) and the rule should not
# claim trafficking confidently.
CYS_DISULFIDE_REGIONS = {
    # GJB2: extracellular loops 1 (residues 41-76) and 2 (residues 153-184)
    # contain disulfide-bonded cysteines. Other Cys are cytoplasmic.
    "GJB2":   [(41, 76), (153, 184)],
    # USH2A: laminin EGF-like and fibronectin disulfide-stabilized regions
    "USH2A":  [(28, 4815)],   # nearly all extracellular — keep broad
    "PCDH15": [(27, 1414)],   # extracellular cadherin domains
    "CDH23":  [(24, 3001)],   # extracellular cadherin domains
    "OTOG":   [(36, 2912)],   # extracellular zonadhesin / vWF domains
    "OTOGL":  [(34, 2299)],   # similar architecture to OTOG
    "CLRN1":  [(28, 175)],    # extracellular Cys-rich N-terminal
}


def is_cys_disulfide_loss(gene: str, protein_change: str) -> bool:
    """Cys → non-Cys substitution within a documented disulfide-stabilized
    extracellular domain → trafficking-leaning mechanism.

    Restricted by per-gene region to avoid over-application on cytoplasmic
    cysteines (e.g., GJB2 C169 in the cytoplasmic linker, where the
    mechanism is LoF protomer destabilization rather than trafficking).
    """
    parsed = _aa1_pos_aa2(protein_change)
    if parsed is None:
        return False
    aa1, pos, aa2 = parsed
    if aa1 != 'C' or aa2 == 'C':
        return False
    regions = CYS_DISULFIDE_REGIONS.get(gene)
    if regions is None:
        return False
    return any(lo <= pos <= hi for lo, hi in regions)


# ── Proline-introduction in alpha-helix / TM / coiled-coil domains ──
# Proline cannot form alpha-helix because its imino nitrogen lacks the H
# needed for backbone H-bonding, AND proline's pyrrolidine ring kinks the
# backbone. Pro introduction in alpha-helix-rich domains (TM helices,
# coiled-coil regions) → folding defect → ER retention / trafficking
# typically.
#
# Per-gene helix/TM region annotations (UniProt domain table):
PROLINE_DISRUPTING_REGIONS = {
    # SLC26A4: 13 transmembrane helices (already in SLC26A4_TM_REGIONS)
    # KCNQ1: TM helices S1-S6
    "KCNQ1":   [(122, 142), (146, 168), (174, 196), (218, 240),
                 (243, 264), (282, 305), (317, 339)],
    # KCNQ4: similar topology to KCNQ1
    "KCNQ4":   [(80, 100), (104, 126), (132, 154), (176, 198),
                 (201, 222), (240, 263), (275, 297)],
    # KCNE1: single TM helix
    "KCNE1":   [(45, 67)],
    # OPA1: dynamin GTPase + coiled-coil + middle domain
    "OPA1":    [(228, 489)],
    # MYO7A: motor head alpha-helices + IQ + coiled-coil tail
    "MYO7A":   [(60, 730), (740, 880), (880, 1020), (1850, 2200)],
    # MYH9 / MYH14: coiled-coil rod domain
    "MYH9":    [(840, 1960)],
    "MYH14":   [(840, 1960)],
    # CDH23: extracellular cadherin domains (β-sheet, but Pro still disrupts strand)
    "CDH23":   [(24, 3001)],
    # PCDH15: extracellular cadherin domains
    "PCDH15":  [(27, 1414)],
    # WFS1: TM helices
    "WFS1":    [(313, 333), (337, 357), (380, 400), (414, 434),
                 (446, 466), (476, 496), (504, 524), (534, 554), (576, 596)],
    # COCH: vWF-like LCCL domain (β-stranded but Pro still disrupts)
    "COCH":    [(33, 130)],
    # SLC4A11: TM helices
    "SLC4A11": [(370, 391), (411, 432), (454, 475), (499, 520),
                 (538, 559), (582, 603), (626, 647), (689, 710),
                 (734, 755), (775, 796), (818, 839), (847, 868), (873, 891)],
    # GJB2: 4 TM helices
    "GJB2":    [(20, 40), (76, 96), (133, 153), (188, 208)],
    # TBC1D24: TBC + TLDc domains
    "TBC1D24": [(1, 559)],
}


def is_proline_introduction_in_helix(gene: str, protein_change: str) -> bool:
    """X → P (proline introduction) in a documented α-helix / TM / coiled-
    coil region → folding/trafficking defect.

    Pro cannot maintain α-helix backbone H-bonding; introducing Pro in a
    structured helix typically disrupts folding and causes ER retention.
    """
    parsed = _aa1_pos_aa2(protein_change)
    if parsed is None:
        return False
    aa1, pos, aa2 = parsed
    if aa2 != 'P' or aa1 == 'P':
        return False
    regions = PROLINE_DISRUPTING_REGIONS.get(gene)
    if regions is None:
        return False
    return any(lo <= pos <= hi for lo, hi in regions)


# ── Public API ──
def predict_mechanism_with_fallback(
    gene: str,
    protein_change: str,
    plm_mech_LoF: float | None,
    plm_mech_DN: float | None,
    plm_mech_trafficking: float | None,
    plm_mech_transport_LOF: float | None,
) -> tuple[str, str, float]:
    """Predict variant mechanism class with structural / position-aware
    fallback over the PLM head.

    Returns (mech_class, source, confidence) where:
      mech_class ∈ {LoF, DN, trafficking, transport_LOF}
      source ∈ {plm_head, structural_collagen, structural_kcnq1, structural_slc26a4, structural_cys}
      confidence ∈ [0.0, 1.0]
    """
    # 1) Collagen Gly-X-Y → DN (highest confidence rule)
    if is_collagen_gly_xy(gene, protein_change):
        return ("DN", "structural_collagen_Gly_X_Y", 0.95)

    # 2) KCNQ1 position-based
    kc = kcnq1_position_class(protein_change) if gene == "KCNQ1" else None
    if kc:
        return (kc, "structural_kcnq1_position", 0.75)

    # 3) SLC26A4 position-based (Wasano 2019)
    if gene == "SLC26A4":
        sc = slc26a4_position_class(protein_change)
        if sc:
            return (sc, "structural_slc26a4_position", 0.65)

    # 4) Cys disulfide loss → trafficking
    if is_cys_disulfide_loss(gene, protein_change):
        return ("trafficking", "structural_cys_disulfide_loss", 0.65)

    # 5) Proline introduction in α-helix / TM / coiled-coil → trafficking
    if is_proline_introduction_in_helix(gene, protein_change):
        return ("trafficking", "structural_pro_helix_break", 0.60)

    # 6) Fall back to PLM head
    plm = {
        "LoF": plm_mech_LoF or 0,
        "DN": plm_mech_DN or 0,
        "trafficking": plm_mech_trafficking or 0,
        "transport_LOF": plm_mech_transport_LOF or 0,
    }
    top = max(plm, key=plm.get)
    return (top, "plm_head", plm[top])
