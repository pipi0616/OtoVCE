"""Score combined Claude-direct baseline (batch 1 + batch 2 = 300 variants)
against framework + DeepSeek-direct on the same variants.
"""
import json
import math
from pathlib import Path

import pandas as pd

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")
PLP = ("Likely pathogenic", "Pathogenic")
BLB = ("Likely benign", "Benign")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n
    den = 1 + z*z/n
    cen = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return max(0.0, cen-half), min(1.0, cen+half)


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
    s_lo, s_hi = wilson(sens, n_y1)
    f_lo, f_hi = wilson(fp, n_y0)
    n_lo, n_hi = wilson(fn, n_y1)
    return dict(label=label, sens=sens, n_y1=n_y1, fp=fp, n_y0=n_y0, fn=fn,
                sens_lo=s_lo, sens_hi=s_hi, fp_lo=f_lo, fp_hi=f_hi, fn_lo=n_lo, fn_hi=n_hi)


def main():
    # Load truths (batches 1-6)
    truths = []
    for b in ['', '_batch2', '_batch3', '_batch4', '_batch5', '_batch6']:
        truths.append(pd.read_parquet(f"/tmp/claude_baseline_truth{b}.parquet"))
    truth = pd.concat(truths, ignore_index=True).drop_duplicates(['gene','protein_change'])
    print(f"Combined truth: N={len(truth)} (y=1: {(truth.y==1).sum()}, y=0: {(truth.y==0).sum()})")

    grades_all = []
    for b in ['', '_batch2', '_batch3', '_batch4', '_batch5', '_batch6']:
        grades_all.extend(json.loads(Path(f"/tmp/claude_baseline_grades{b}.json").read_text()))
    grades = pd.DataFrame(grades_all).rename(columns={'pc': 'protein_change'})
    grades = grades.drop_duplicates(['gene','protein_change'])
    print(f"Combined grades: N={len(grades)}")

    merged = truth.merge(grades[['gene','protein_change','classification']],
                          on=['gene','protein_change'], how='left')
    merged_full = merged[merged.classification.notna()]
    print(f"Successfully merged: {len(merged_full)}/{len(truth)}")

    # Claude-direct
    claude_m = metrics(merged_full, 'classification', 'Claude-direct (combined)')

    # DeepSeek-direct on same N
    ds = pd.read_parquet(CACHE / "llm_only_baseline_val_temporal_extended_1885.parquet")
    ds_match = truth.merge(ds[['gene','protein_change','llm_only_class']],
                            on=['gene','protein_change'], how='left')
    ds_full = ds_match[ds_match.llm_only_class.notna()]
    ds_m = metrics(ds_full, 'llm_only_class', 'DeepSeek-direct (same N)')

    # Framework
    fw = pd.read_parquet(CACHE / "agent_run_val_temporal_extended_1885_llm_lit_v2_v3_pp3_active.parquet")
    fw_match = truth.merge(fw[['gene','protein_change','cls_with_pp3_with_llm']],
                            on=['gene','protein_change'], how='left')
    fw_full = fw_match[fw_match.cls_with_pp3_with_llm.notna()]
    fw_m = metrics(fw_full, 'cls_with_pp3_with_llm', 'Framework v3+ (same N)')

    print()
    print("=" * 110)
    for m in [claude_m, ds_m, fw_m]:
        print(f"{m['label']:32s}  "
              f"sens={m['sens']}/{m['n_y1']}={100*m['sens']/m['n_y1']:5.1f}% [{100*m['sens_lo']:5.1f}, {100*m['sens_hi']:5.1f}]   "
              f"FP={m['fp']}/{m['n_y0']}={100*m['fp']/m['n_y0']:.2f}% [{100*m['fp_lo']:.2f}, {100*m['fp_hi']:.2f}]   "
              f"FN={m['fn']}/{m['n_y1']}={100*m['fn']/m['n_y1']:.2f}% [{100*m['fn_lo']:.2f}, {100*m['fn_hi']:.2f}]")


if __name__ == "__main__":
    main()
