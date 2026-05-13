"""step3_llm/dvd_pmid_rule.py — PS4_DVD: PMID-count case-prevalence rule.

DVD-curated literature counts as PS4 case-prevalence proxy. Strength tiers
follow ClinGen SVI 2018 PS4 calibration (proband-count ladder), one tier
LOWER than the spec because we count PMID reports rather than counted
unique probands (more conservative).

Strength rubric (n_pmid → PS4_DVD strength):
   2–5    →  supporting  (+1 pt)
   6–9    →  moderate    (+2 pt)
   10+    →  strong      (+4 pt)

Veto (rule does NOT fire) when ANY benign-direction rule already fires:
  BS1 (frequency)  | BA1 (stand-alone)  | BS2 (homozygotes)
  | BS3_t1 (curated benign function)
This protects against well-known benign variants (e.g. GJB2 Thr123Asn,
n_pmid=42 but MAF 0.6%) being mis-rescued.

Combination with LLM PS4 (Tier-2): take the MAX strength to avoid double-
counting the same evidence. PS4_DVD is NEVER additive on top of PS4_t2.

INPUT  : step3_llm/outputs/tier2_<split>.csv  (or tier1_<split>.csv if no LLM)
OUTPUT : step3_llm/outputs/tier2_<split>.csv  (in-place add of PS4_dvd_* cols)

Usage:
  python step3_llm/dvd_pmid_rule.py val_dvd_strong
  python step3_llm/dvd_pmid_rule.py                # all splits with n_pmid available
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "step1_enrich/inputs/hearing_data/splits"
OUT_DIR = ROOT / "step3_llm/outputs"

REGISTERED_SPLITS = [
    "val_temporal_extended",
    "val_holdgene_otof",
    "val_dvd_strong",
]


def ps4_dvd_strength(n_pmid: int, benign_veto: bool) -> str:
    """Apply PS4_DVD strength rubric with veto."""
    if benign_veto or n_pmid is None or n_pmid < 2:
        return "none"
    if n_pmid >= 10:
        return "strong"
    if n_pmid >= 6:
        return "moderate"
    if n_pmid >= 2:
        return "supporting"
    return "none"


def max_strength(*strengths: str) -> str:
    """Take the strongest of multiple strengths (used to combine PS4_DVD vs PS4_t2)."""
    order = ["none", "supporting", "moderate", "strong", "very_strong"]
    best = "none"
    for s in strengths:
        if not s:
            continue
        s = str(s).lower()
        if s in order and order.index(s) > order.index(best):
            best = s
    return best


def process_split(split: str) -> Path | None:
    # Prefer tier2 if it exists (already has LLM PS4_t2), else fall back to tier1.
    tier2 = OUT_DIR / f"tier2_{split}.csv"
    tier1 = OUT_DIR / f"tier1_{split}.csv"
    csv = tier2 if tier2.exists() else tier1
    if not csv.exists():
        print(f"  [{split}] ⏭  no tier1/tier2: {csv.name}")
        return None
    split_csv = SPLITS_DIR / f"{split}.csv"
    if not split_csv.exists():
        print(f"  [{split}] ⏭  no split metadata: {split_csv.name}")
        return None
    split_df = pd.read_csv(split_csv, low_memory=False)
    if "n_pmid" not in split_df.columns:
        print(f"  [{split}] ⏭  no n_pmid column in split CSV (DVD-only feature)")
        return None

    df = pd.read_csv(csv)
    df = df.merge(
        split_df[["gene", "protein_change", "n_pmid"]].drop_duplicates(),
        on=["gene", "protein_change"], how="left",
    )

    # Veto: benign-direction rules already firing
    veto_cols = ["BA1_fired", "BS1_fired", "BS2_fired"]
    if "BS3_t1_fired" in df.columns:
        veto_cols.append("BS3_t1_fired")
    veto = df[veto_cols].fillna(False).astype(bool).any(axis=1)
    # Veto also when LLM said benign (BS3_t2_strength != none)
    if "BS3_t2_strength" in df.columns:
        veto = veto | (df.BS3_t2_strength.fillna("none") != "none")

    df["PS4_dvd_strength"] = [ps4_dvd_strength(int(n) if pd.notna(n) else 0, bool(v))
                              for n, v in zip(df.n_pmid.fillna(0), veto)]
    df["PS4_dvd_evidence"] = [
        f"DVD PMID count={int(n)} (no benign rule firing)" if pd.notna(n) and not v else
        (f"DVD PMID count={int(n) if pd.notna(n) else 0}; veto by benign rule" if v else "no PMID data")
        for n, v in zip(df.n_pmid, veto)
    ]

    # Combine with PS4_t2: take max
    if "PS4_t2_strength" in df.columns:
        df["PS4_combined_strength"] = [
            max_strength(t2, dvd) for t2, dvd in
            zip(df.PS4_t2_strength.fillna("none"), df.PS4_dvd_strength)
        ]
    else:
        df["PS4_combined_strength"] = df.PS4_dvd_strength

    df.to_csv(csv, index=False)
    fire = (df.PS4_dvd_strength != "none").sum()
    dist = df[df.PS4_dvd_strength != "none"].PS4_dvd_strength.value_counts().to_dict()
    print(f"  [{split}] ✓ {csv.name}  PS4_dvd fired: {fire}  dist={dist}")
    return csv


def main() -> None:
    splits = sys.argv[1:] if len(sys.argv) > 1 else REGISTERED_SPLITS
    print(f"step3 PS4_DVD rule — adding PMID-count case-prevalence to "
          f"{len(splits)} split(s)")
    for s in splits:
        process_split(s)


if __name__ == "__main__":
    main()
