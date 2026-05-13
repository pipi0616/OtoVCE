"""step3_llm/aggregate_step3.py — Re-aggregate Tavtigian with Step 3 evidence.

Reads the Tier-1 (and later Tier-2) augmented CSV, adds the new PS3/BS3
strengths to step2's net_pts, and produces the final per-variant call
with continuous P_post_step3.

Math: net_pts_step3 = net_pts_step2 + STRENGTH_POINTS[PS3_t1] - STRENGTH_POINTS[BS3_t1]
                   (+ later: PS3_t2/BS3_t2/PS4_t2 from LLM evaluator)

INPUT  : step3_llm/outputs/tier1_<split>.csv
OUTPUT : step3_llm/outputs/aggregated_<split>.csv
         identity + step2 cols + PS3_t1/BS3_t1 + net_pts_step3 + p_post_step3 + final_class

USAGE  :
  python step3_llm/aggregate_step3.py                        # all splits
  python step3_llm/aggregate_step3.py val_temporal_extended  # one or more
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rules.hl_vcep_engine import STRENGTH_POINTS  # noqa: E402

INPUT_DIR = ROOT / "step3_llm" / "outputs"
OUTPUT_DIR = ROOT / "step3_llm" / "outputs"

REGISTERED_SPLITS = [
    "val_temporal_extended",
    "val_holdgene_otof",
    "val_dvd_strong",
    "val_mave_kcnq4",
]

_TAV_LOG_PRIOR_ODDS = math.log(0.10 / 0.90)
_TAV_LOG_OR_PER_PT = math.log(350) / 8


def tavtigian_posterior(net_pts: int, prior: float = 0.10) -> float:
    log_odds = math.log(prior / (1 - prior)) + _TAV_LOG_OR_PER_PT * net_pts
    return 1.0 / (1.0 + math.exp(-log_odds))


def classify(net_pts: int, ba1_triggered: bool) -> str:
    if ba1_triggered:
        return "Benign"
    if net_pts >= 10:
        return "Pathogenic"
    if net_pts >= 6:
        return "Likely pathogenic"
    if net_pts <= -7:
        return "Benign"
    if net_pts <= -1:
        return "Likely benign"
    return "VUS"


def add_evidence_pts(row: pd.Series) -> int:
    """Compute additional net_pts from Tier-1, Tier-2, and DVD-PMID evidence.

    PS3 adds +pts (pathogenic). BS3 adds -pts (benign). PS4 (case prevalence)
    adds +pts. PS4 from LLM (Tier-2) and PS4 from DVD PMIDs are combined via
    MAX (PS4_combined_strength) — never additive — to avoid double-counting
    the same literature.
    """
    delta = 0
    # Tier 1 functional
    delta += STRENGTH_POINTS.get(str(row.get("PS3_t1_strength", "none")), 0)
    delta -= STRENGTH_POINTS.get(str(row.get("BS3_t1_strength", "none")), 0)
    # Tier 2 functional (LLM)
    delta += STRENGTH_POINTS.get(str(row.get("PS3_t2_strength", "none")), 0)
    delta -= STRENGTH_POINTS.get(str(row.get("BS3_t2_strength", "none")), 0)
    # PS4 case-prevalence: prefer the combined column (max of LLM PS4 and DVD-PMID),
    # fall back to LLM PS4 only when combined col is absent.
    ps4 = row.get("PS4_combined_strength") or row.get("PS4_t2_strength") or "none"
    delta += STRENGTH_POINTS.get(str(ps4), 0)
    return delta


def process_split(split: str) -> Path | None:
    # Prefer tier2 (Tier-1 + LLM) if present, fall back to tier1-only.
    tier2 = INPUT_DIR / f"tier2_{split}.csv"
    tier1 = INPUT_DIR / f"tier1_{split}.csv"
    csv_in = tier2 if tier2.exists() else tier1
    if not csv_in.exists():
        print(f"  [{split}] ⏭  skip — no tier1/tier2: {csv_in.name}")
        return None

    df = pd.read_csv(csv_in)
    print(f"  [{split}] reading {csv_in.name}: {len(df)} variants")

    # Use Tier-1 ONLY by default; Tier-2 cols (PS3_t2_*) auto-included if present.
    df["delta_pts_step3"] = df.apply(add_evidence_pts, axis=1)
    df["net_pts_step3"] = df["net_pts"] + df["delta_pts_step3"]
    ba1 = df.get("BA1_fired", pd.Series([False] * len(df))).astype(bool)
    df["final_class"] = [classify(int(n), bool(b))
                          for n, b in zip(df.net_pts_step3, ba1)]
    df["p_post_step3"] = df.net_pts_step3.apply(tavtigian_posterior)

    csv_out = OUTPUT_DIR / f"aggregated_{split}.csv"
    df.to_csv(csv_out, index=False)
    print(f"  [{split}] ✓ wrote {csv_out.relative_to(ROOT)}")

    # Diagnostic: how many variants changed class vs step2?
    changed = (df.preliminary_class != df.final_class).sum()
    print(f"    class changed: {changed}/{len(df)}")
    if changed:
        moves = df[df.preliminary_class != df.final_class][[
            "preliminary_class", "final_class"]].value_counts()
        for (prev, new), c in moves.items():
            print(f"      {prev} → {new}: {c}")
    print(f"    final class dist: {dict(df.final_class.value_counts())}")
    return csv_out


def main() -> None:
    splits = sys.argv[1:] if len(sys.argv) > 1 else REGISTERED_SPLITS
    print(f"step3 aggregate — combining step2 + Tier-1/Tier-2 evidence on "
          f"{len(splits)} split(s)")
    for s in splits:
        process_split(s)


if __name__ == "__main__":
    main()
