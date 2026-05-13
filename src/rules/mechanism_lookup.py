"""Tier 1 functional evidence lookup — deterministic PS3/BS3 from curated
wet-lab data stored in mechanism_labels.csv.

Only applies where variants have REAL experimental data per Brnich 2019
criteria. Rule-based annotations (e.g. MYO7A 'motor head', KCNQ4 'pore
residue') are NOT used here — they belong to PM1 (hotspot), not PS3
(functional).

Supported source:
  SLC26A4  — Wasano et al. 2019 (PMID 31599023): HEK293 HCO3-/Cl-
             antiport assay, n=3 replicates, positive/negative controls.
             `note` format: "surface=Yes|No hco3=X.Y%"
  GJB2     — literature-curated dominant-negative hotspots (5 variants)

Thresholds for SLC26A4 (Wasano 2019 controls):
  hco3 <= 20%   → severe loss-of-function   → PS3 strong   + trafficking
  hco3 <= 50%   → partial loss-of-function  → PS3 moderate
  hco3 >= 80%   → WT-like function           → BS3 supporting
  surface = No   → trafficking defect         → PS3 moderate (additional)
"""

from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd

from .context import Variant, RuleResult


HEARING_DATA = Path("/Users/pipi/Projects/QAFI_Paper/hearing/data")
MECHANISM_CSV = HEARING_DATA / "external/mechanism_labels.csv"


@lru_cache(maxsize=1)
def _load_mechanism_table() -> pd.DataFrame:
    """Load mechanism_labels with only rows backed by real wet-lab data."""
    df = pd.read_csv(MECHANISM_CSV)
    # SLC26A4: all from Wasano HEK293 assay (PMID 31599023) ✓ real data
    # GJB2:    7 rows, 5 "known dominant-negative hotspot" from literature ✓
    # KCNQ4 / MYO7A: rule-based → exclude from PS3 tier
    keep = df[df.gene.isin(["SLC26A4", "GJB2"])].copy()
    return keep


def _parse_slc26a4_note(note: str) -> tuple[Optional[bool], Optional[float]]:
    """Parse 'surface=Yes|No hco3=X.Y%' → (surface_ok, hco3_pct)."""
    if not isinstance(note, str):
        return (None, None)
    surf_m = re.search(r"surface=(Yes|No)", note)
    hco_m = re.search(r"hco3=([\d.]+)%", note)
    surface_ok = surf_m.group(1) == "Yes" if surf_m else None
    hco3 = float(hco_m.group(1)) if hco_m else None
    return (surface_ok, hco3)


def apply_mechanism_ps3_bs3(v: Variant) -> list[RuleResult]:
    """Apply PS3/BS3 from curated functional data.

    Returns [ps3_result, bs3_result]. Both may be not-triggered.
    """
    table = _load_mechanism_table()
    m = table[(table.gene == v.gene) & (table.protein_change == v.protein_change)]

    none_ps3 = RuleResult("PS3", False, "none",
                          "no curated functional data (Tier 1 miss)")
    none_bs3 = RuleResult("BS3", False, "none",
                          "no curated functional data (Tier 1 miss)")

    if m.empty:
        return [none_ps3, none_bs3]

    row = m.iloc[0]
    pmid = row.get("evidence_pmid", "")
    mech = row.get("mechanism_class", "")
    note = row.get("note", "")

    # ─── SLC26A4: Wasano et al. 2019 (PMID 31599023) ─────────────────
    if v.gene == "SLC26A4":
        surface_ok, hco3 = _parse_slc26a4_note(note)
        if hco3 is None:
            return [none_ps3, none_bs3]

        evid = (f"Wasano et al. 2019 (PMID {pmid}): HEK293 HCO3-/Cl- "
                f"antiport assay — hco3 transport={hco3:.0f}%, "
                f"surface expression={'Yes' if surface_ok else 'No'}")

        # Severe LoF + trafficking: PS3 strong
        if hco3 <= 20 and surface_ok is False:
            return [
                RuleResult("PS3", True, "strong",
                           evid + " (severe LoF with trafficking defect)"),
                none_bs3,
            ]
        # Severe LoF only
        if hco3 <= 20:
            return [
                RuleResult("PS3", True, "strong",
                           evid + " (severe loss of function)"),
                none_bs3,
            ]
        # Partial LoF
        if hco3 <= 50:
            return [
                RuleResult("PS3", True, "moderate",
                           evid + " (partial loss of function)"),
                none_bs3,
            ]
        # WT-like (benign functional)
        if hco3 >= 80:
            return [
                none_ps3,
                RuleResult("BS3", True, "supporting",
                           evid + " (WT-like function)"),
            ]
        # Indeterminate 50-80%
        return [none_ps3, none_bs3]

    # ─── GJB2: literature-curated dominant-negative / trafficking ────
    if v.gene == "GJB2":
        mech_lower = str(mech).lower()
        note_lower = str(note).lower()

        if "dominant-negative" in note_lower or mech_lower in ("dn", "dn_gating"):
            return [
                RuleResult("PS3", True, "moderate",
                           f"GJB2 literature-curated dominant-negative hotspot "
                           f"(PMID {pmid})"),
                none_bs3,
            ]
        if "trafficking" in mech_lower or "trafficking" in note_lower:
            return [
                RuleResult("PS3", True, "supporting",
                           f"GJB2 literature-curated trafficking defect "
                           f"(PMID {pmid})"),
                none_bs3,
            ]

    return [none_ps3, none_bs3]


def tier1_coverage_summary(df: pd.DataFrame) -> dict:
    """Report how many variants in a DataFrame can be resolved by Tier 1."""
    n = len(df)
    from_slc26a4 = ((df.gene == "SLC26A4")
                    & df.protein_change.isin(
                        _load_mechanism_table()
                        [_load_mechanism_table().gene == "SLC26A4"]
                        .protein_change)).sum()
    from_gjb2 = ((df.gene == "GJB2")
                 & df.protein_change.isin(
                     _load_mechanism_table()
                     [_load_mechanism_table().gene == "GJB2"]
                     .protein_change)).sum()
    return {
        "n": n,
        "tier1_SLC26A4": int(from_slc26a4),
        "tier1_GJB2": int(from_gjb2),
        "tier1_total": int(from_slc26a4 + from_gjb2),
        "tier1_pct": round(100 * (from_slc26a4 + from_gjb2) / n, 1),
    }
