"""step3_llm/import_legacy_tier2.py — Import old v3 Brnich PS3/BS3/PS4
strengths into the new step3 architecture.

The old pipeline (src/scoring/run_agent_full.py) called DeepSeek-V3 for all
VUS variants and stored Brnich strengths in:
  data/cache/agent_run_<split>_..._mech_aware_v2.parquet
   columns: ps3_strength / bs3_strength / ps4_strength
            llm_rationale / llm_pmids_cited / pmids_used / llm_assay_type ...

Rather than re-running ($12+ in API calls), we read those parquets and join
them onto the new step3a tier1_<split>.csv so aggregate_step3.py picks up
PS3_t2_strength / BS3_t2_strength / PS4_t2_strength columns naturally.

INPUT  : step3_llm/outputs/tier1_<split>.csv          (from step3a)
         data/cache/agent_run_<split>_*_mech_aware_v2.parquet  (legacy)
OUTPUT : step3_llm/outputs/tier2_<split>.csv

USAGE  :
  python step3_llm/import_legacy_tier2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache"
OUT_DIR = ROOT / "step3_llm/outputs"

LEGACY_PARQUETS = {
    "val_temporal_extended":
        "agent_run_val_temporal_extended_1885_llm_lit_v2.parquet",
    "val_holdgene_otof":
        "agent_run_val_holdgene_otof_205_mech_aware_v2.parquet",
    "val_dvd_strong":
        "agent_run_val_dvd_strong_2835.parquet",
}

# Legacy → new column rename
COL_MAP = {
    "ps3_strength": "PS3_t2_strength",
    "bs3_strength": "BS3_t2_strength",
    "ps4_strength": "PS4_t2_strength",
    "llm_rationale": "PS_t2_rationale",
    "llm_pmids_cited": "PS_t2_pmids",
    "llm_assay_type": "PS_t2_assay",
    "tier": "PS_t2_tier",
}


def process_split(split: str) -> Path | None:
    tier1_csv = OUT_DIR / f"tier1_{split}.csv"
    legacy = CACHE / LEGACY_PARQUETS[split]
    if not tier1_csv.exists():
        print(f"  [{split}] ⏭  step3a missing: {tier1_csv.name}")
        return None
    if not legacy.exists():
        print(f"  [{split}] ⏭  legacy parquet missing: {legacy.name}")
        return None

    df = pd.read_csv(tier1_csv)
    leg = pd.read_parquet(legacy)
    keep = ["gene", "protein_change"] + list(COL_MAP.keys())
    keep = [c for c in keep if c in leg.columns]
    leg_sub = leg[keep].rename(columns=COL_MAP)

    n_before = len(df)
    df = df.merge(leg_sub, on=["gene", "protein_change"], how="left")
    assert len(df) == n_before, "merge changed row count"

    # Backfill: if no legacy LLM call, set strengths to 'none'
    for c in ["PS3_t2_strength", "BS3_t2_strength", "PS4_t2_strength"]:
        if c in df.columns:
            df[c] = df[c].fillna("none")
        else:
            df[c] = "none"

    n_llm = (df.PS3_t2_strength.fillna("none") != "none").sum() + \
            (df.BS3_t2_strength.fillna("none") != "none").sum() + \
            (df.PS4_t2_strength.fillna("none") != "none").sum()

    csv_out = OUT_DIR / f"tier2_{split}.csv"
    df.to_csv(csv_out, index=False)
    print(f"  [{split}] ✓ wrote {csv_out.relative_to(ROOT)}")
    print(f"    Tier-2 strength fires (any of PS3/BS3/PS4): {n_llm}")
    for c in ["PS3_t2_strength", "BS3_t2_strength", "PS4_t2_strength"]:
        dist = df[c].value_counts().to_dict()
        # filter out 'none'
        dist = {k: v for k, v in dist.items() if k != "none"}
        if dist:
            print(f"    {c:<22} {dist}")
    return csv_out


def main() -> None:
    splits = sys.argv[1:] if len(sys.argv) > 1 else list(LEGACY_PARQUETS.keys())
    print(f"step3b legacy-import — pulling Brnich strengths from old v3 "
          f"parquets for {len(splits)} split(s)")
    for s in splits:
        process_split(s)


if __name__ == "__main__":
    main()
