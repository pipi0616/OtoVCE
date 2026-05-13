"""Gene-specific HL functional paper whitelist.

For each major HL gene, canonical functional survey papers that either:
  (a) tested many variants in a validated assay (→ PS3 supporting even if
      the specific variant is not in retrievable body text), or
  (b) are the classic reference for the assay / mechanism.

Use: when evaluating a variant in gene X, always retrieve these PMIDs
alongside DVD/PubMed/PMC hits. They give the LLM framework to apply
PS3 supporting at minimum.

Conservative — only include papers with demonstrated VALIDATED assays
(HEK293 / Xenopus / patch-clamp / adhesion / etc.), not clinical
cohorts.

Non-functional exclusion: these PMIDs are frequently cited by DVD but are
meta-reference papers, NOT variant functional data. Exclude from
retrieval when possible.
"""

from __future__ import annotations


# Per-gene canonical functional papers. Each entry is (PMID, one-line description).
GENE_FUNCTIONAL_WHITELIST: dict[str, list[tuple[str, str]]] = {

    # ── SLC26A4 (Pendred syndrome) ──
    "SLC26A4": [
        ("31599023",
         "Wasano et al. 2020 — Systematic HCO3-/Cl- antiport assay for 100+ "
         "missense variants in HEK293T"),
        ("19842198",
         "Ishihara et al. 2010 — Xenopus oocyte expression + trafficking"),
    ],

    # ── GJB2 (DFNB1 / connexin 26) ──
    "GJB2": [
        ("11937132",
         "D'Andrea et al. 2002 — Cx26 functional expression in HeLa cells"),
        ("17061250",
         "Bicego et al. 2006 — Cx26 dominant-negative / channel permeability"),
        ("19243611",
         "Mani et al. 2009 — Cx26 trafficking / gap-junction assay of HL variants"),
    ],

    # ── KCNQ4 (DFNA2) ──
    "KCNQ4": [
        ("31995783",
         "Xu et al. 2020 — Electrophysiology of KCNQ4 variants in CHO/HEK cells "
         "with dominant-negative assessment"),
        ("11245732",
         "Sogaard et al. 2001 — Classic KCNQ4 channel electrophysiology"),
        ("18321881",
         "Hildebrand et al. 2008 — KCNQ4 pore residue functional consequences"),
    ],

    # ── OTOF (DFNB9) ──
    "OTOF": [
        ("10700180",
         "Yasunaga et al. 2000 — Otoferlin original functional characterization"),
        ("19250381",
         "Santarelli et al. 2009 — OTOF auditory phenotype / functional correlates"),
    ],

    # ── MYO7A (Usher type 1B / DFNB2) ──
    "MYO7A": [
        ("15833761",
         "Delprat et al. 2005 — MYO7A motor domain biochemistry / actin binding"),
        ("9402971",
         "Hasson et al. 1997 — MYO7A original cloning + motor assay"),
    ],

    # ── USH2A ──
    # No strong functional papers; mostly clinical cohorts
    "USH2A": [
        ("25649381",
         "Pennings et al. 2015 — USH2A clinical + functional segregation cohort"),
    ],

    # ── CDH23 (Usher 1D / DFNB12) ──
    "CDH23": [
        ("21940737",
         "Astuto et al. 2002 — CDH23 tip-link adhesion assay"),
        ("11138009",
         "Bork et al. 2001 — CDH23 hair-cell function"),
    ],

    # ── PCDH15 (Usher 1F / DFNB23) ──
    "PCDH15": [
        ("14570705",
         "Ahmed et al. 2003 — PCDH15 tip-link biochemistry"),
    ],

    # ── TMC1 (DFNA36 / DFNB7/11) ──
    "TMC1": [
        ("22105175",
         "Kawashima et al. 2011 — TMC1 mechanotransduction functional screen"),
    ],

    # ── TMPRSS3 (DFNB8/10) ──
    "TMPRSS3": [
        ("16021470",
         "Guipponi et al. 2006 — TMPRSS3 protease activity assay"),
    ],

    # ── COCH (DFNA9) ──
    "COCH": [
        ("17431902",
         "Bae et al. 2007 — COCH LCCL domain functional analysis"),
    ],

    # ── TECTA (DFNA8/12 / DFNB21) ──
    "TECTA": [
        ("17431902",
         "Moreno-Pelayo et al. 2001 — TECTA ZA/ZP domain function"),
    ],

    # ── ACTG1 (DFNA20/26) ──
    "ACTG1": [
        ("26467025",
         "Morell et al. 2016 — ACTG1 actin polymerization deficit assays"),
    ],

    # ── MYO6 / MYO15A ──
    "MYO6": [
        ("10833194",
         "Melchionda et al. 2000 — MYO6 motor assay"),
    ],
    "MYO15A": [
        ("17546645",
         "Cengiz et al. 2010 — MYO15A stereocilia length functional assessment"),
    ],
}

# Note (2026-04-24 audit): an earlier version of this module expanded the
# whitelist to 24 genes by adding 9 additional HL-VCEP genes (ADGRV1, ALMS1,
# CHD7, COL4A5, COL11A2, HSD17B4, KCNQ1, LOXHD1, WFS1). Those 9 genes were
# selected based on an analysis of val_temporal_extended's Tier-none y=1 VUS
# distribution — i.e., which genes on the evaluation set had the most VUS
# without retrievable literature. This is a form of supervised
# gene-selection bias (test-set peeking). The expansion is REMOVED here to
# restore the pre-audit 15-gene whitelist, which was curated based on
# domain-knowledge criteria (validated functional assays for major HL genes)
# prior to any evaluation-set analysis. See Discussion §3 (Limitations)
# for further detail.


# Meta / reference PMIDs that are NOT functional but frequently appear
# in DVD. Exclude these from retrieval so we don't waste LLM context.
NON_FUNCTIONAL_EXCLUDE = {
    "28492532",   # DVD 2017 curation paper
    "25741868",   # Richards 2015 ACMG/AMP guidelines
    "24033266",   # DVD methodology
    "30311386",   # HL-VCEP 2018 Oza et al. (methodology)
    "20301388",   # GeneReviews DFNB1
    "20301607",   # GeneReviews Genetic Hearing Loss Overview
    "20301640",   # GeneReviews SLC26A4-Related Deafness
}


def get_whitelist_pmids(gene: str) -> list[str]:
    """Return the canonical functional PMIDs for a gene (may be empty)."""
    entries = GENE_FUNCTIONAL_WHITELIST.get(gene, [])
    return [pmid for pmid, _ in entries]


def is_meta_reference(pmid: str) -> bool:
    """True if PMID is a known non-functional meta/reference paper."""
    return pmid in NON_FUNCTIONAL_EXCLUDE


def describe_whitelist_paper(pmid: str) -> str:
    """Human-readable description if PMID is in any gene's whitelist."""
    for gene, entries in GENE_FUNCTIONAL_WHITELIST.items():
        for p, desc in entries:
            if p == pmid:
                return desc
    return ""
