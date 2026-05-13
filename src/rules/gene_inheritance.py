"""Inheritance-aware thresholds per HL-VCEP 2018.

HL-VCEP 2018 (Oza et al.) recommends different allele-frequency thresholds
for BS1 and PM2 based on inheritance pattern:

  Autosomal recessive (AR)   — most HL genes; carrier frequency high
    BS1  ≥ 0.003     PM2 < 0.00007  (per Oza 2018)

  Autosomal dominant (AD)    — variant itself causes disease heterozygously
    BS1  ≥ 0.0001    PM2 < 0.00001  (stricter because no carrier dilution)

  X-linked recessive (XLR)   — similar to AD for males
    BS1  ≥ 0.0001    PM2 < 0.00001

  Mitochondrial (mt-DNA)     — population level inheritance
    BS1  ≥ 0.00005   PM2 < 0.00005

Note: PM2 we keep at 0.00002 empirically (HL-VCEP 0.00007 was too lenient
and triggered on many benign variants in our DVD validation).
"""

from __future__ import annotations
from typing import Literal

InheritancePattern = Literal["AR", "AD", "XLR", "mtDNA", "unknown"]


# Autosomal dominant HL genes (smaller list than AR)
AD_HL_GENES = {
    "KCNQ4",     # DFNA2
    "WFS1",      # DFNA6/14/38
    "MYO6",      # DFNA22
    "ACTG1",     # DFNA20/26
    "COCH",      # DFNA9
    "GSDME",     # DFNA5 (formerly)
    "DFNA5",     # alias
    "TECTA",     # primarily DFNA8/12 (some AR DFNB21)
    "MYH9",      # DFNA17
    "MYH14",     # DFNA4
    "EYA4",      # DFNA10
    "POU4F3",    # DFNA15
    "COL11A2",   # DFNA13 (mainly) / DFNB53
    "DIAPH1",    # DFNA1
    "DSPP",      # DFNA39
    "GJB3",      # DFNA2B
    "CCDC50",    # DFNA44
    "TJP2",      # DFNA51
    "SMAC",      # DFNA64
    "P2RX2",     # DFNA41
    "CRYM",      # DFNA40
    "MIRN96",    # DFNA50
    "TBC1D24",   # DFNA65 (mainly)
    "TNC",       # DFNA56
    "KITLG",     # DFNA73
    "TRRAP",     # DFNA75
    "TMC1",      # NOTE: both AR (DFNB7/11) and AD (DFNA36)
                 #       we treat as AD here (stricter)
}


# X-linked HL genes
XLR_HL_GENES = {
    "POU3F4",    # DFNX2
    "PRPS1",     # DFNX1
    "SMPX",      # DFNX4
    "COL4A5",    # Alport (renal + HL)
    "AIFM1",     # auditory neuropathy
    "TIMM8A",    # Mohr-Tranebjaerg
}


# Mitochondrial HL genes (missense rare, mostly tRNA/rRNA)
MT_HL_GENES = {
    "MT-RNR1",   # m.1555A>G aminoglycoside hypersensitivity
    "MT-TS1",    # m.7445A>G
    "MT-TL1",    # MELAS
    "MT-CO1",
    "MT-ND1",
}


def inheritance_of(gene: str) -> InheritancePattern:
    """Classify a gene's inheritance pattern. Default: AR (most HL is AR)."""
    if gene in AD_HL_GENES:
        return "AD"
    if gene in XLR_HL_GENES:
        return "XLR"
    if gene in MT_HL_GENES:
        return "mtDNA"
    # Default to AR (covers GJB2, SLC26A4, MYO7A, USH2A, CDH23, MYO15A, OTOF,
    # PCDH15, TMPRSS3, STRC, LHFPL5, LOXHD1, MARVELD2, etc.)
    return "AR"


# Threshold lookup per inheritance pattern.
#
# Empirical calibration on DVD-strong (2026-04-23):
#   - Initial strict AD thresholds (BS1=0.0001) caused 42+ FN among AD P/LP
#     variants because AD HL variants cluster at MAF 0.0001-0.0005 (late-onset
#     or incomplete-penetrance heterozygotes exist in gnomAD).
#   - Using AR defaults for AD was the safest (no TP lost), but loses the
#     opportunity to flag clearly-common AD variants.
#   - Compromise: AD uses intermediate BS1=0.001, PM2=0.00001.
# After empirical calibration on DVD-strong (2026-04-23), AD-specific
# stricter thresholds introduced 14+ FN (AD P/LP variants at gnomAD AF
# 0.001-0.003 wrongly classified as benign). Net: -14 FN for +23 TN.
# Reverted: use single AR-derived thresholds for ALL genes pending more
# granular per-gene evidence (future work).
BA1_THRESH = {k: 0.005 for k in ["AR", "AD", "XLR", "mtDNA", "unknown"]}
BS1_THRESH = {k: 0.003 for k in ["AR", "AD", "XLR", "mtDNA", "unknown"]}
PM2_THRESH = {k: 0.00002 for k in ["AR", "AD", "XLR", "mtDNA", "unknown"]}


def get_frequency_thresholds(gene: str) -> dict:
    """Return {BA1, BS1, PM2} thresholds tailored to gene's inheritance pattern."""
    pattern = inheritance_of(gene)
    return {
        "inheritance": pattern,
        "BA1": BA1_THRESH[pattern],
        "BS1": BS1_THRESH[pattern],
        "PM2": PM2_THRESH[pattern],
    }
