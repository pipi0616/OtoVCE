"""PVS1 — null variant classification per HL-VCEP 2018 + Abou Tayoun 2018 SVI.

The HL-VCEP 2018 (Oza et al., Hum Mutat 2018) specifies that PVS1 applies
to predicted null variants — nonsense, frameshift, canonical splice
(±1, ±2), exon-level deletions, and start-loss — in genes where
loss-of-function (LOF) is an established disease mechanism.

Strength assignment follows the SVI 2018 PVS1 decision tree
(Abou Tayoun et al., Hum Mutat 2018; PMID 29282788) under the
ClinGen Bayesian point system (Tavtigian 2020):

  Variant consequence       Default strength      Notes
  ─────────────────────────────────────────────────────────────────────
  nonsense (Ter)            PVS1 Very Strong (+8) subject to NMD-escape
                                                  downgrade in the last
                                                  exon (TODO — needs exon
                                                  annotation, see below)
  frameshift                PVS1 Very Strong (+8) ditto
  canonical splice ±1,±2    PVS1 Very Strong (+8) TODO — needs splice
                                                  annotation, see below
  start-loss (Met1Xxx)      PVS1 Moderate (+2)    Abou Tayoun §5
                                                  (downgraded unless
                                                  alternative start
                                                  within first 100
                                                  codons is absent)

  stop_loss                 NOT scored by PVS1.   Goes to PM4 instead
                                                  (Tavtigian +2). PVS1
                                                  is for predicted-NMD
                                                  variants; stop_loss
                                                  extends the protein
                                                  rather than truncates.

KNOWN LIMITATIONS (paper Discussion §):
  1. NMD escape not downgraded — last-exon nonsense / frameshift
     should drop from Very Strong to Strong per Abou Tayoun §3, but
     we lack per-variant exon annotation. Affects ~10-15% of nonsense.
     TODO: integrate Ensembl REST / VEP exon coordinates.
  2. Canonical splice ±1/±2 not detected — we only have protein-level
     consequence labels from step1's infer_consequence(). Variants
     where step1 cannot infer protein change (splice variants in the
     input parquet) are not in our missense-focused pipeline anyway,
     so empirical impact is 0 for current splits but the rule is
     incomplete for future expansion.
     TODO: add SpliceAI integration.

Gene mechanism note:
  Genes treated as LOF here include some "dominant" genes (eg. MYO6,
  ACTG1, MYH9, MYH14, KCNQ1) where heterozygous LOF causes disease
  via haploinsufficiency. PVS1 still applies — the mechanism is LOF,
  the inheritance is dominant. This is consistent with Oza 2018.
  Genes where the dominant disease is via DN/GOF (KCNQ4, COCH, GJB3)
  are in DN_GOF_GENES below and get a two-step strength downgrade.
"""
from __future__ import annotations
from .context import Variant, RuleResult


# HL-VCEP 2018 genes with established LOF disease mechanism.
# Conservative subset — excludes genes where DN / GOF are documented
# alongside LOF (KCNQ4, COCH, GJB3 → see DN_GOF_GENES below).
#
# Sorted alphabetically. Sources annotated when from a specific audit;
# unannotated entries are from HL-VCEP 2018 Table S1.
LOF_MECHANISM_GENES = frozenset({
    "ABHD12",     # PHARC syndrome (AR LoF) [val_temporal stuck-pool 2026-04-30]
    "ACTG1",      # DFNA20/26 (haploinsufficiency, AD-LOF)
    "ADGRV1",     # USH2C
    "ALMS1",      # Alström syndrome
    "ATP2B2",     # DFNA82 (LoF) [InterVar audit 2026-04-25]
    "ATP6V0A4",   # Distal renal tubular acidosis + HL
    "ATP6V1B1",   # Distal renal tubular acidosis + HL
    "BCS1L",      # GRACILE / Björnstad syndrome
    "BSND",       # DFNB73 (Bartter syndrome IV)
    "CABP2",      # DFNB93
    "CCDC50",     # DFNA44
    "CDC14A",     # DFNB32
    "CDH23",      # USH1D / DFNB12
    "CEP250",     # Usher-like AR HL [val_temporal stuck-pool 2026-04-30]
    "CHD7",       # CHARGE syndrome
    "CHRNA10",    # auditory hair cell signaling
    "CHRNA9",     # auditory hair cell signaling
    "CIB2",       # DFNB48
    "CLDN14",     # DFNB29
    "CLRN1",      # Usher IIIA [InterVar audit 2026-04-25]
    "COL11A1",    # Stickler — HL component LOF
    "COL11A2",    # DFNA13 / DFNB53 — HL component LOF
    "COL2A1",     # Stickler — HL component
    "COL4A3",     # Alport — HL component
    "COL4A4",     # Alport — HL component
    "COL4A5",     # X-linked Alport — HL component
    "COL9A1",     # Stickler-related
    "COL9A2",     # Stickler-related
    "COL9A3",     # Stickler-related
    "DIAPH1",     # DFNA1 (LoF/haploinsufficiency)
    "DIAPH3",     # AUNA1
    "DFNB59",     # = PJVK alias
    "DNMT1",      # ADCA-DN syndrome
    "EDN3",       # Waardenburg type 4B
    "EDNRB",      # Waardenburg type 4A
    "EPS8",       # DFNB102
    "EPS8L2",     # DFNB106
    "ERLIN2",     # SPG18 with HL
    "ESRRB",      # DFNB35
    "EYA1",       # BOR1 syndrome (LoF / haploinsufficiency) [InterVar audit]
    "EYA4",       # DFNA10
    "FGF3",       # LAMM syndrome (AR HL)
    "FOXI1",      # Pendred-like
    "GATA3",      # HDR syndrome
    "GIPC3",      # DFNB15/72/95
    "GJB2",       # DFNB1A — most common AR HL gene
    "GJB6",       # DFNB1B
    "GPSM2",      # DFNB82 (Chudley-McCullough)
    "GRHL2",      # DFNA28
    "GRXCR1",     # DFNB25
    "GRXCR2",     # DFNB101
    "GSDME",      # DFNA5 (formerly)
    "HSD17B4",    # D-bifunctional protein deficiency [InterVar audit]
    "ILDR1",      # DFNB42
    "KCNE1",      # JLN syndrome (LoF cause of HL component)
    "KCNQ1",      # JLN syndrome (AR LoF for HL component)
    "LARS2",      # Perrault syndrome
    "LHFPL5",     # DFNB67 (= TMHS alias)
    "LOXHD1",     # DFNB77
    "LRTOMT",     # DFNB63 (AR LoF) [val_temporal stuck-pool 2026-04-30]
    "MARVELD2",   # DFNB49
    "MITF",       # Waardenburg 2A (haploinsufficiency)
    "MSRB3",      # DFNB74
    "MYH14",      # DFNA4
    "MYH9",       # DFNA17 / Epstein syndrome
    "MYO15A",     # DFNB3
    "MYO3A",      # DFNB30
    "MYO6",       # DFNB37 (AR LoF) / DFNA22 (mostly LoF haploinsufficiency)
    "MYO7A",      # USH1B / DFNB2 / DFNA11
    "NLRP12",     # AR HL
    "OPA1",       # DOA-plus (HL component)
    "OTOA",       # DFNB22
    "OTOF",       # DFNB9 — auditory neuropathy
    "OTOG",       # DFNB18B
    "OTOGL",      # DFNB84B
    "P2RX2",      # DFNA41
    "PAX3",       # Waardenburg 1
    "PBX1",       # CAKUTHED + HL (LoF) [InterVar audit]
    "PCDH15",     # USH1F / DFNB23
    "PDZD7",      # USH2C modifier / DFNB57
    "PJVK",       # DFNB59
    "PNPT1",      # DFNB70
    "POU3F4",     # X-linked DFNX2
    "POU4F3",     # DFNA15 (haploinsufficiency)
    "PTPRQ",      # DFNB84 [InterVar audit]
    "RDX",        # DFNB24
    "SALL1",      # Townes-Brocks (AD haploinsufficiency, HL) [val_temporal stuck-pool]
    "SERAC1",     # MEGDEL (AR LoF) [InterVar audit]
    "SGPL1",      # SPLIS syndrome (AR LoF) [val_temporal stuck-pool]
    "SIX1",       # BOR2
    "SIX5",       # BOR-related
    "SLC26A4",    # Pendred / DFNB4 — most common syndromic AR HL
    "SLC4A11",    # CHED2 + Harboyan [InterVar audit]
    "SLC52A3",    # Brown-Vialetto-Van Laere with HL
    "SLITRK6",    # DFNMYP3
    "SMPX",       # X-linked DFNX4
    "SOX10",      # Waardenburg 2E / 4C / PCWH
    "STRC",       # DFNB16
    "SYNE4",      # DFNB76
    "TBC1D24",    # DFNA65 (mainly) / DOORS / EIEE
    "TECTA",      # DFNA8/12 (haploinsufficiency for AD; also AR DFNB21)
    "TMC1",       # DFNB7/11 / DFNA36
    "TMHS",       # = LHFPL5 alias
    "TMPRSS3",    # DFNB8/10
    "TPRN",       # DFNB79
    "TRIOBP",     # DFNB28
    "USH1C",      # USH1C / DFNB18
    "USH1G",      # USH1G
    "USH2A",      # USH2A / RP39
    "WFS1",       # DFNA6/14/38 / Wolfram
    "WHRN",       # DFNB31 / USH2D
    "XPA",        # Xeroderma pigmentosum + HL component
})


# Genes where dominant-negative or gain-of-function dominates — be
# more cautious with PVS1 (we still apply it but at moderate strength)
DN_GOF_GENES = frozenset({
    "KCNQ4",   # Most KCNQ4 disease alleles are dominant-negative
    "COCH",    # COCH disease via accumulated misfolded protein, not pure LOF
    "GJB3",    # Some GJB3 alleles act dominantly
})


def _consequence_normalized(c: str | None) -> str:
    """Standardise the consequence label."""
    if c is None:
        return ""
    c = str(c).strip().lower()
    if c in ("nonsense", "stop_gained", "stop-gained", "ter"):
        return "nonsense"
    if c in ("frameshift", "frameshift_variant", "fs"):
        return "frameshift"
    if c in ("start_loss", "start_lost", "initiator_codon", "start-loss"):
        return "start_loss"
    if c in ("splice_donor", "splice_acceptor", "splice_donor_variant",
             "splice_acceptor_variant"):
        return "splice"   # not currently scored
    return c


def apply_pvs1(v: Variant) -> RuleResult:
    """Apply PVS1 per HL-VCEP 2018 + SVI 2018 decision tree.

    Returns a RuleResult with strength in {strong, moderate, supporting,
    none}; triggered=True when PVS1 fires.
    """
    cons = _consequence_normalized(getattr(v, "consequence", ""))
    gene = v.gene

    # Splice variants — flagged but not scored (no splice annotation)
    if cons == "splice":
        return RuleResult(
            "PVS1", False, "none",
            "PVS1 not scored: canonical splice ±1/±2 annotation unavailable")

    # Only score null-effect consequences
    if cons not in ("nonsense", "frameshift", "start_loss"):
        return RuleResult("PVS1", False, "none",
                          f"not a null variant (consequence={cons or 'unknown'})")

    # Gene must have LOF mechanism per HL-VCEP 2018
    if gene in DN_GOF_GENES:
        # DN/GOF gene — apply two-step downgrade per SVI 2018
        if cons in ("nonsense", "frameshift"):
            return RuleResult(
                "PVS1", True, "strong",
                f"PVS1 strong: {cons} in {gene} (DN/GOF gene; "
                f"two-step downgrade from very-strong default)")
        return RuleResult(
            "PVS1", True, "supporting",
            f"PVS1 supporting: {cons} in {gene} (DN/GOF gene; conservative)")

    if gene not in LOF_MECHANISM_GENES:
        # Gene not on HL-VCEP LOF list — be conservative, don't fire
        return RuleResult(
            "PVS1", False, "none",
            f"PVS1 not applied: gene {gene} not on HL-VCEP LOF mechanism list")

    # Standard PVS1 strength assignment per Abou Tayoun 2018 default,
    # WITH NMD escape proxy downgrade.
    if cons in ("nonsense", "frameshift"):
        if v.nmd_escape_proxy:
            return RuleResult(
                "PVS1", True, "strong",
                f"PVS1 strong: {cons} in HL-VCEP LOF gene {gene}; "
                f"aa_pos {v.aa_pos}/{v.protein_length} "
                f"({100*v.aa_pos/v.protein_length:.1f}%) > 95% threshold — "
                f"NMD escape proxy active, downgraded from very_strong "
                f"(Abou Tayoun 2018 §3 last-exon escape)"
            )
        return RuleResult(
            "PVS1", True, "very_strong",
            f"PVS1 very_strong: {cons} in HL-VCEP LOF gene {gene} "
            f"(Abou Tayoun 2018 default; not in NMD escape window)")

    if cons == "start_loss":
        return RuleResult(
            "PVS1", True, "moderate",
            f"PVS1 moderate: start-loss in HL-VCEP LOF gene {gene} "
            f"(SVI 2018 §5 default; alternative-start downgrade not scored)")

    return RuleResult("PVS1", False, "none", "no PVS1 trigger")
