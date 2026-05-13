"""Validate v3+ architecture on FULL val_dvd_strong (2208 dedup variants),
NOT just the 1000 v2-sample subset. LLM grades are missing for the 1208
variants outside the v2 sample, so this script reports:

  (a) rule-engine-only metrics on full N=2208 (no LLM)
  (b) rule + LLM metrics on the 1000 v2-sample subset (current Table 1)

This gives a complete picture of architecture performance on the full
DVD-strong-evidence variant set.
"""
from __future__ import annotations
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rules.context import variant_from_row, RuleResult  # noqa: E402
from src.rules.hl_vcep_engine import run_rules, tavtigian_score  # noqa: E402

CACHE = ROOT / "data" / "cache"
PLP = ("Likely pathogenic", "Pathogenic")
BLB = ("Likely benign", "Benign")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n
    den = 1 + z*z/n
    cen = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return max(0.0, cen-half), min(1.0, cen+half)


def main():
    enriched = pd.read_parquet(
        CACHE / "enriched_val_dvd_strong_with_hhl_and_clean_predictors.parquet"
    )

    # Replicate production dedup against val_temporal_extended
    vt = pd.read_parquet(CACHE / "enriched_val_temporal_extended_with_hhl.parquet")
    vt_keys = set(zip(vt.gene, vt.protein_change))
    before = len(enriched)
    df = enriched[~enriched.apply(
        lambda r: (r.gene, r.protein_change) in vt_keys, axis=1
    )].reset_index(drop=True)
    print(f"val_dvd_strong: {before} → {len(df)} after dedup vs val_temporal")
    print(f"y=1: {(df.y==1).sum()}, y=0: {(df.y==0).sum()}")
    print()

    # Run rule engine on every row
    print("Running rule engine on full N (no LLM)...")
    rows = []
    for i, (_, row) in enumerate(df.iterrows()):
        v = variant_from_row(row)
        rules = run_rules(v, with_agent=False)
        score = tavtigian_score(rules)
        rows.append(dict(
            gene=row.gene, protein_change=row.protein_change, y=row.y,
            cls=score['classification'], net=score['net_pts'],
        ))
        if (i+1) % 500 == 0:
            print(f"  {i+1}/{len(df)}")
    out = pd.DataFrame(rows)
    out.to_parquet(CACHE / "rule_only_full_val_dvd_strong.parquet", index=False)

    # Metrics
    plp = out.cls.isin(PLP)
    blb = out.cls.isin(BLB)
    y1 = out.y == 1
    y0 = out.y == 0
    sens = int((y1 & plp).sum())
    n_y1 = int(y1.sum())
    fp = int((y0 & plp).sum())
    n_y0 = int(y0.sum())
    fn = int((y1 & blb).sum())

    sens_lo, sens_hi = wilson(sens, n_y1)
    fp_lo, fp_hi = wilson(fp, n_y0)
    fn_lo, fn_hi = wilson(fn, n_y1)

    print(f"\n=== FULL val_dvd_strong (N={len(out)}) — rule-engine-only ===")
    print(f"  Sens: {sens}/{n_y1} = {100*sens/n_y1:.1f}% [{100*sens_lo:.1f}%, {100*sens_hi:.1f}%]")
    print(f"  FP:   {fp}/{n_y0} = {100*fp/n_y0:.2f}% [{100*fp_lo:.2f}%, {100*fp_hi:.2f}%]")
    print(f"  FN:   {fn}/{n_y1} = {100*fn/n_y1:.2f}% [{100*fn_lo:.2f}%, {100*fn_hi:.2f}%]")

    # Compare to 1000-sample subset
    v2 = pd.read_parquet(CACHE / "agent_run_val_dvd_strong_1000_mech_aware_v2.parquet")
    v2_keys = set(zip(v2.gene, v2.protein_change))
    sub = out[out.apply(lambda r: (r.gene, r.protein_change) in v2_keys, axis=1)]
    plp_sub = sub.cls.isin(PLP)
    blb_sub = sub.cls.isin(BLB)
    y1_sub = sub.y == 1
    y0_sub = sub.y == 0
    sens_sub = int((y1_sub & plp_sub).sum())
    fp_sub = int((y0_sub & plp_sub).sum())
    fn_sub = int((y1_sub & blb_sub).sum())
    n_y1_sub = int(y1_sub.sum())
    n_y0_sub = int(y0_sub.sum())

    print(f"\n=== 1000-sample subset — rule-engine-only (cross-check) ===")
    print(f"  Sens: {sens_sub}/{n_y1_sub} = {100*sens_sub/n_y1_sub:.1f}%")
    print(f"  FP:   {fp_sub}/{n_y0_sub} = {100*fp_sub/n_y0_sub:.2f}%")
    print(f"  FN:   {fn_sub}/{n_y1_sub} = {100*fn_sub/n_y1_sub:.2f}%")

    # The "missing 1208" (full minus subset)
    extra = out[~out.apply(lambda r: (r.gene, r.protein_change) in v2_keys, axis=1)]
    plp_e = extra.cls.isin(PLP)
    blb_e = extra.cls.isin(BLB)
    y1_e = extra.y == 1
    y0_e = extra.y == 0
    print(f"\n=== Variants OUTSIDE 1000 v2 sample — rule-only N={len(extra)} ===")
    print(f"  y=1: {int(y1_e.sum())}, y=0: {int(y0_e.sum())}")
    print(f"  Sens (rule-only): {int((y1_e & plp_e).sum())}/{int(y1_e.sum())} = {100*int((y1_e & plp_e).sum())/max(1,int(y1_e.sum())):.1f}%")
    print(f"  FP:   {int((y0_e & plp_e).sum())}/{int(y0_e.sum())} = {100*int((y0_e & plp_e).sum())/max(1,int(y0_e.sum())):.2f}%")
    print(f"  FN:   {int((y1_e & blb_e).sum())}/{int(y1_e.sum())} = {100*int((y1_e & blb_e).sum())/max(1,int(y1_e.sum())):.2f}%")


if __name__ == "__main__":
    main()
