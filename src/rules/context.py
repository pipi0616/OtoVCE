"""Shared types: Variant + RuleResult.

All rule modules import from here to keep data interface consistent.
"""

from dataclasses import dataclass
from typing import Optional
import pandas as pd


@dataclass
class Variant:
    """Variant with all fields needed by the rule engine."""
    # identity
    gene: str
    protein_change: str
    aa_pos: int
    consequence: Optional[str] = None   # missense / nonsense / frameshift / start_loss / synonymous

    # frequency
    gnomad_af: Optional[float] = None

    # predictors — leaky (REVEL/AM/CADD trained on or evaluated against ClinVar)
    # retained on the Variant struct for legacy code paths but PP3/BP4
    # consensus uses the clean predictors below.
    revel: Optional[float] = None
    am_score: Optional[float] = None
    am_pred: Optional[str] = None
    cadd_phred: Optional[float] = None

    # predictors — clean (zero ClinVar training overlap)
    # EVE (Frazer 2021), ESM1b (Brandes 2023), PrimateAI (Sundaram 2018)
    eve_score: Optional[float] = None        # 0-1, higher = more pathogenic
    eve_rank: Optional[float] = None
    esm1b_score: Optional[float] = None      # negative log-likelihood; lower = more damaging
    esm1b_rank: Optional[float] = None       # rankscore 0-1, higher = more damaging
    primateai_score: Optional[float] = None  # 0-1, higher = more damaging
    primateai_rank: Optional[float] = None

    # gene-level constraint
    gene_mis_z: Optional[float] = None
    gene_mis_oe: Optional[float] = None
    gene_lof_pLI: Optional[float] = None
    gene_lof_oe: Optional[float] = None

    # structural / domain
    in_domain: bool = False
    domain_name: Optional[str] = None
    domain_type: Optional[str] = None

    # residue-based flags (pre-computed from ClinVar HHL)
    ps1: bool = False
    pm5: bool = False
    pm5_strong: bool = False

    # HL-specific multi-task PLM priors (Phase-4 v3 delta_mt model).
    # Joined onto enriched parquets via step1_enrich step_hhl().
    # Absent for non-merged inputs; downstream rules treat None as
    # "skip" (rule does not fire).
    plm_pred_pb: Optional[float] = None
    plm_mech_LOF: Optional[float] = None
    plm_mech_DN: Optional[float] = None
    plm_mech_trafficking: Optional[float] = None
    plm_mech_transport_LOF: Optional[float] = None
    plm_dbgain_pred: Optional[float] = None

    # gnomAD homozygous counts — for BS2 (healthy adult homozygous evidence).
    # Populated by step1_enrich step_clean_predictors() from myvariant.info.
    # Total = exome + genome cohorts; None if both absent.
    gnomad_hom_total: Optional[int] = None
    gnomad_hom_exome: Optional[int] = None
    gnomad_hom_genome: Optional[int] = None

    # Protein length (canonical UniProt isoform) — for PVS1 NMD escape proxy.
    # nmd_escape_proxy: True when nonsense/frameshift's aa_pos > 0.95 *
    # protein_length (rough proxy for "last exon" NMD escape per ACMG/SVI).
    # Both populated by step1_enrich step_domains().
    protein_length: Optional[int] = None
    nmd_escape_proxy: bool = False


@dataclass
class RuleResult:
    """Outcome of applying one ACMG rule."""
    rule: str
    triggered: bool
    strength: str
    evidence: str


def variant_from_row(row) -> Variant:
    """Build a Variant from a parquet row (Series or dict)."""
    def g(col, default=None):
        v = row.get(col, default) if hasattr(row, "get") else getattr(row, col, default)
        if v is None:
            return default
        if isinstance(v, float) and pd.isna(v):
            return default
        return v

    return Variant(
        gene=g("gene", ""),
        protein_change=g("protein_change", ""),
        aa_pos=int(g("aa_pos", 0) or 0),
        consequence=g("consequence"),
        gnomad_af=g("final_maf"),
        revel=g("final_revel"),
        am_score=g("final_am_score"),
        am_pred=g("final_am_pred"),
        cadd_phred=g("final_cadd"),
        eve_score=g("mv_eve_score"),
        eve_rank=g("mv_eve_rank"),
        esm1b_score=g("mv_esm1b_score"),
        esm1b_rank=g("mv_esm1b_rank"),
        primateai_score=g("mv_primateai_score"),
        primateai_rank=g("mv_primateai_rank"),
        gene_mis_z=g("gene_mis_z"),
        gene_mis_oe=g("gene_mis_oe"),
        gene_lof_pLI=g("gene_lof_pLI"),
        gene_lof_oe=g("gene_lof_oe"),
        in_domain=bool(g("in_domain", False)),
        domain_name=g("domain_name"),
        domain_type=g("domain_type"),
        ps1=bool(g("PS1", False)),
        pm5=bool(g("PM5", False)),
        pm5_strong=bool(g("PM5_Strong", False)),
        plm_pred_pb=g("plm_pred_pb"),
        plm_mech_LOF=g("plm_mech_LOF"),
        plm_mech_DN=g("plm_mech_DN"),
        plm_mech_trafficking=g("plm_mech_trafficking"),
        plm_mech_transport_LOF=g("plm_mech_transport_LOF"),
        plm_dbgain_pred=g("plm_dbgain_pred"),
        gnomad_hom_total=(int(g("mv_gnomad_hom_total"))
                          if g("mv_gnomad_hom_total") is not None else None),
        gnomad_hom_exome=(int(g("mv_gnomad_hom_exome"))
                          if g("mv_gnomad_hom_exome") is not None else None),
        gnomad_hom_genome=(int(g("mv_gnomad_hom_genome"))
                           if g("mv_gnomad_hom_genome") is not None else None),
        protein_length=(int(g("protein_length"))
                        if g("protein_length") is not None else None),
        nmd_escape_proxy=bool(g("nmd_escape_proxy", False)),
    )
