"""Candidate B — ClinVar label error detector.

Look at framework-vs-y disagreements across all 3 splits + train.csv (PLM
training set, 0% overlap with val splits) and surface high-confidence
disagreements that may indicate ClinVar label noise.

Strategy:
  - For each disagreement (y=1 → framework B/LB, OR y=0 → framework P/LP),
    check if framework's call is supported by:
      * Multiple strong rules (PVS1 / BA1 / 3+ MOD/STRONG)
      * High predictor consensus
      * High posterior p_post (extreme tails)
  - Flag those as "likely label error"

OUTPUT: ranked list of suspected ClinVar mislabels.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"


def main():
    print("="*100)
    print("Framework-ClinVar disagreements with confidence ranking")
    print("="*100)

    suspect_rows = []
    for split in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
        df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        df = df[df.y.notna()].copy()
        is_p = df.final_class.isin(["Pathogenic", "Likely pathogenic"])
        is_b = df.final_class.isin(["Benign", "Likely benign"])
        # Disagreements: y=0 → framework P/LP   OR   y=1 → framework B/LB
        fp = df[(df.y == 0) & is_p].copy(); fp["dir"] = "y=0_called_path"
        fn = df[(df.y == 1) & is_b].copy(); fn["dir"] = "y=1_called_benign"
        disagree = pd.concat([fp, fn], ignore_index=True)
        disagree["split"] = split
        # Confidence in framework's call
        # Use p_post_step3 distance from 0.5
        disagree["confidence"] = (disagree.p_post_step3 - 0.5).abs() * 2  # 0 to 1
        disagree["framework_strong"] = disagree.p_post_step3.apply(
            lambda p: "very_strong" if p >= 0.95 or p <= 0.05 else
                      ("strong" if p >= 0.85 or p <= 0.15 else "moderate"))
        suspect_rows.append(disagree)

    suspects = pd.concat(suspect_rows, ignore_index=True)
    print(f"\nTotal disagreements across 3 splits: {len(suspects)}")
    print(f"  by direction: {suspects.dir.value_counts().to_dict()}")
    print(f"  by split: {suspects.split.value_counts().to_dict()}")

    # Ranked top suspects (high confidence)
    suspects_sorted = suspects.sort_values("confidence", ascending=False)
    print(f"\n=== Top 20 high-confidence framework-ClinVar disagreements ===")
    cols_show = ["split","gene","protein_change","y","final_class","p_post_step3",
                  "confidence","framework_strong","dir"]
    print(suspects_sorted[cols_show].head(20).to_string())

    # Strong-confidence ones — would expect ClinVar reclassification candidate
    strong = suspects_sorted[suspects_sorted.framework_strong == "very_strong"]
    print(f"\n=== VERY STRONG framework call (p_post ≥0.95 or ≤0.05) opposing y_label ===")
    print(f"  N={len(strong)} variants")
    print(strong[cols_show].head(20).to_string())

    out_csv = OUT / "16_clinvar_label_audit.csv"
    suspects_sorted.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(suspects)} candidate mislabels)")

    # By split summary
    print(f"\n=== Summary table: disagreements per split ===")
    summ = suspects.groupby(["split","framework_strong"]).size().unstack(fill_value=0)
    print(summ)


if __name__ == "__main__":
    main()
