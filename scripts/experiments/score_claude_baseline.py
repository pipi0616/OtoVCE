"""Score the Claude-direct LLM-only baseline against ground truth and
compare to (1) DeepSeek-direct baseline, (2) full framework.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import pandas as pd

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")

PLP = ("Likely pathogenic", "Pathogenic")
BLB = ("Likely benign", "Benign")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, cen - half), min(1.0, cen + half)


def metrics(df: pd.DataFrame, cls_col: str, label: str) -> dict:
    y1 = df.y == 1
    y0 = df.y == 0
    plp = df[cls_col].isin(PLP)
    blb = df[cls_col].isin(BLB)
    sens = int((y1 & plp).sum())
    n_y1 = int(y1.sum())
    fp = int((y0 & plp).sum())
    n_y0 = int(y0.sum())
    fn = int((y1 & blb).sum())
    sens_lo, sens_hi = wilson(sens, n_y1)
    fp_lo, fp_hi = wilson(fp, n_y0)
    fn_lo, fn_hi = wilson(fn, n_y1)
    return dict(
        label=label,
        sens=sens, n_y1=n_y1,
        sens_pct=100 * sens / max(1, n_y1),
        sens_ci=(100 * sens_lo, 100 * sens_hi),
        fp=fp, n_y0=n_y0,
        fp_pct=100 * fp / max(1, n_y0),
        fp_ci=(100 * fp_lo, 100 * fp_hi),
        fn=fn,
        fn_pct=100 * fn / max(1, n_y1),
        fn_ci=(100 * fn_lo, 100 * fn_hi),
    )


def fmt(m: dict) -> str:
    return (
        f"{m['label']:35s}  "
        f"sens={m['sens']}/{m['n_y1']}={m['sens_pct']:5.1f}% "
        f"[{m['sens_ci'][0]:.1f}, {m['sens_ci'][1]:.1f}]   "
        f"FP={m['fp']}/{m['n_y0']}={m['fp_pct']:.2f}% "
        f"[{m['fp_ci'][0]:.2f}, {m['fp_ci'][1]:.2f}]   "
        f"FN={m['fn']}/{m['n_y1']}={m['fn_pct']:.2f}% "
        f"[{m['fn_ci'][0]:.2f}, {m['fn_ci'][1]:.2f}]"
    )


def main():
    truth = pd.read_parquet("/tmp/claude_baseline_truth.parquet")
    grades = json.loads(Path("/tmp/claude_baseline_grades.json").read_text())
    grades_df = pd.DataFrame(grades)
    merged = truth.merge(
        grades_df[["gene", "pc", "classification", "confidence"]].rename(columns={"pc": "protein_change"}),
        on=["gene", "protein_change"], how="left",
    )
    print(f"Merged {len(merged)} variants ({merged.classification.notna().sum()} graded)")

    # Claude-direct on the 100 sample
    claude_m = metrics(merged, "classification", "Claude-direct (this 100 sample)")

    # DeepSeek-direct baseline on the SAME 100 variants
    ds = pd.read_parquet(CACHE / "llm_only_baseline_val_temporal_extended_1885.parquet")
    ds_match = truth.merge(
        ds[["gene", "protein_change", "llm_only_class"]],
        on=["gene", "protein_change"], how="left",
    )
    ds_m = metrics(ds_match, "llm_only_class", "DeepSeek-direct (same 100)")

    # Framework on the SAME 100 variants
    fw = pd.read_parquet(CACHE / "agent_run_val_temporal_extended_1885_llm_lit_v2_v3_pp3_active.parquet")
    fw_match = truth.merge(
        fw[["gene", "protein_change", "cls_with_pp3_with_llm"]],
        on=["gene", "protein_change"], how="left",
    )
    fw_m = metrics(fw_match, "cls_with_pp3_with_llm", "Framework v3+ (same 100)")

    print()
    print("=" * 100)
    print(fmt(claude_m))
    print(fmt(ds_m))
    print(fmt(fw_m))
    print("=" * 100)

    # Disagreement audit
    print("\nClaude vs Framework disagreements (Claude calls B/LB but framework P/LP):")
    bad = merged.merge(
        fw[["gene", "protein_change", "cls_with_pp3_with_llm"]],
        on=["gene", "protein_change"], how="left",
    )
    miss = bad[bad.classification.isin(BLB) & bad.cls_with_pp3_with_llm.isin(PLP)]
    print(miss[["gene", "protein_change", "y", "classification", "cls_with_pp3_with_llm"]].to_string())

    print("\nClaude calls VUS but y=1 (sensitivity loss):")
    vus_y1 = merged[(merged.y == 1) & (merged.classification == "VUS")]
    print(f"  N={len(vus_y1)}")
    print(vus_y1[["gene", "protein_change"]].to_string())

    print("\nClaude FP (calls P/LP but y=0):")
    claude_fp = merged[(merged.y == 0) & merged.classification.isin(PLP)]
    print(claude_fp[["gene", "protein_change", "classification", "confidence"]].to_string())


if __name__ == "__main__":
    main()
