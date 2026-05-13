"""step3_llm/tier1_lookup.py — Step 3a: Deterministic PS3/BS3 evidence lookup.

Reads step2 fired-rules CSV, applies Tier-1 deterministic functional-evidence
lookup against curated wet-lab data (Wasano 2019 SLC26A4 + GJB2 hotspots),
emits PS3_t1 / BS3_t1 strength columns. NO LLM CALLS, zero cost.

The lookup logic is reused verbatim from src/rules/mechanism_lookup.py — it
implements Brnich 2019 calibration thresholds (hco3 <= 20% → PS3 strong,
50% → moderate, >= 80% → BS3 supporting).

INPUT  : step2_rules/outputs/rules_fired_<split>.csv
OUTPUT : step3_llm/outputs/tier1_<split>.csv
         identical columns + PS3_t1_fired / strength / evidence
                            + BS3_t1_fired / strength / evidence

USAGE  :
  python step3_llm/tier1_lookup.py                        # all splits
  python step3_llm/tier1_lookup.py val_temporal_extended  # one or more
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rules.context import variant_from_row  # noqa: E402
from src.rules.mechanism_lookup import apply_mechanism_ps3_bs3  # noqa: E402

INPUT_DIR = ROOT / "step2_rules" / "outputs"
OUTPUT_DIR = ROOT / "step3_llm" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REGISTERED_SPLITS = [
    "val_temporal_extended",
    "val_holdgene_otof",
    "val_dvd_strong",
    "val_mave_kcnq4",
]


def process_split(split: str) -> Path | None:
    csv_in = INPUT_DIR / f"rules_fired_{split}.csv"
    if not csv_in.exists():
        print(f"  [{split}] ⏭  skip — step2 missing: {csv_in.name}")
        return None

    df = pd.read_csv(csv_in)
    print(f"  [{split}] reading {csv_in.name}: {len(df)} variants")

    ps3_strengths, ps3_evidence = [], []
    bs3_strengths, bs3_evidence = [], []
    fire_ps3 = 0
    fire_bs3 = 0
    strength_dist: dict[str, int] = {}

    for _, row in df.iterrows():
        v = variant_from_row(row)
        ps3, bs3 = apply_mechanism_ps3_bs3(v)
        ps3_strengths.append(ps3.strength)
        ps3_evidence.append(ps3.evidence)
        bs3_strengths.append(bs3.strength)
        bs3_evidence.append(bs3.evidence)
        if ps3.triggered:
            fire_ps3 += 1
            strength_dist["PS3_" + ps3.strength] = (
                strength_dist.get("PS3_" + ps3.strength, 0) + 1)
        if bs3.triggered:
            fire_bs3 += 1
            strength_dist["BS3_" + bs3.strength] = (
                strength_dist.get("BS3_" + bs3.strength, 0) + 1)

    df["PS3_t1_fired"] = [s != "none" for s in ps3_strengths]
    df["PS3_t1_strength"] = ps3_strengths
    df["PS3_t1_evidence"] = ps3_evidence
    df["BS3_t1_fired"] = [s != "none" for s in bs3_strengths]
    df["BS3_t1_strength"] = bs3_strengths
    df["BS3_t1_evidence"] = bs3_evidence

    csv_out = OUTPUT_DIR / f"tier1_{split}.csv"
    df.to_csv(csv_out, index=False)
    print(f"  [{split}] ✓ wrote {csv_out.relative_to(ROOT)} "
          f"({len(df)} rows × {len(df.columns)} cols)")
    print(f"    PS3 fired: {fire_ps3}  BS3 fired: {fire_bs3}")
    if strength_dist:
        for k in sorted(strength_dist):
            print(f"      {k:<22} {strength_dist[k]}")
    return csv_out


def main() -> None:
    splits = sys.argv[1:] if len(sys.argv) > 1 else REGISTERED_SPLITS
    print(f"step3a tier1_lookup — applying deterministic PS3/BS3 to "
          f"{len(splits)} split(s)")
    for s in splits:
        process_split(s)


if __name__ == "__main__":
    main()
