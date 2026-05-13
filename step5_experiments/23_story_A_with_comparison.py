"""Story A — VUS Triage Scoring vs single-predictor ranking.

For VUS variants on val_temporal_extended + val_dvd_strong:
  Rank by 5 methods; pick top-N; compute hit rate (y=1 fraction in top-N).
  Higher hit rate = better triage / prioritization.

Methods compared:
  1. Framework triage_score (gap-aware + signal-aware)
  2. Framework p_post_step3 alone
  3. REVEL score
  4. AlphaMissense
  5. HHL multi-task PLM
  6. CADD

OUTPUT: per-method hit rate at N=50, 100, 200, 500, 1000.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"


def main():
    all_vus = []
    for split in ["val_temporal_extended","val_dvd_strong"]:
        df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        df = df[df.y.notna() & df.preliminary_class.eq("VUS")].copy()
        # Merge predictors from step1 + parquet
        enr = pd.read_csv(ROOT / "step1_enrich/outputs" / f"enriched_{split}.csv", low_memory=False)
        keep = [c for c in ["gene","protein_change","mv_revel_score_full",
                            "final_revel","final_am_score","final_cadd",
                            "mv_eve_score","mv_esm1b_rank","mv_primateai_score",
                            "plm_pred_pb"] if c in enr.columns]
        df = df.merge(enr[keep], on=["gene","protein_change"], how="left",
                      suffixes=("","_enr"))
        # Pull AM from parquet
        parq_p = ROOT / "data/cache" / {
            "val_temporal_extended":"enriched_val_temporal_extended_temporal_clean_with_clean_predictors.parquet",
            "val_dvd_strong":"enriched_val_dvd_strong_with_clean_predictors.parquet",
        }[split]
        if parq_p.exists():
            p = pd.read_parquet(parq_p)
            for c in ["mv_am_score_full","mv_revel_score_full","mv_cadd_phred_full"]:
                if c in p.columns and c not in df.columns:
                    df = df.merge(p[["gene","protein_change",c]],
                                  on=["gene","protein_change"], how="left")
        # Compute framework triage score
        df["gap_to_LP"] = (6 - df.net_pts).clip(lower=0)
        for c in ["PP3_fired","PP4_HL_mech_fired","PP_PLM_supporting_fired","PM1_fired","PM5_fired"]:
            if c not in df.columns: df[c] = False
        df["P_signals"] = sum(df[c].fillna(False).astype(bool).astype(int)
                               for c in ["PP3_fired","PP4_HL_mech_fired",
                                         "PP_PLM_supporting_fired","PM1_fired","PM5_fired"])
        df["framework_triage"] = -df.gap_to_LP * 100 + df.P_signals * 10 + df.p_post_step3
        df["split"] = split
        all_vus.append(df)
    all_df = pd.concat(all_vus, ignore_index=True)
    print(f"Total VUS pool (val_temporal + val_dvd_strong): {len(all_df)}")
    print(f"  y=1: {(all_df.y==1).sum()}, y=0: {(all_df.y==0).sum()}")

    # Methods (higher = more likely pathogenic = should be prioritized)
    methods = {
        "Framework triage_score":  "framework_triage",
        "Framework p_post":        "p_post_step3",
        "HHL multi-task PLM":      "plm_pred_pb",
        "REVEL":                   "mv_revel_score_full" if "mv_revel_score_full" in all_df.columns else "final_revel",
        "AlphaMissense":           "mv_am_score_full",
        "ESM1b rank":              "mv_esm1b_rank",
        "CADD":                    "mv_cadd_phred_full" if "mv_cadd_phred_full" in all_df.columns else "final_cadd",
    }
    Ns = [50, 100, 200, 500, 1000]

    # Compute hit rate at each N for each method
    results = []
    for name, col in methods.items():
        if col not in all_df.columns:
            continue
        sub = all_df[all_df[col].notna()].copy()
        sub_sorted = sub.sort_values(col, ascending=False)
        n_y1_total = (sub.y == 1).sum()
        for N in Ns:
            top = sub_sorted.head(N)
            hits = (top.y == 1).sum()
            hit_rate = hits / N
            recall = hits / max(1, n_y1_total)
            results.append({
                "method": name, "col": col, "coverage_N": len(sub),
                "top_N": N, "y=1_in_top_N": int(hits),
                "hit_rate_pct": hit_rate * 100,
                "recall_at_N_pct": recall * 100,
            })
    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT / "23_story_A_comparison.csv", index=False)

    # Print pivot
    print(f"\n=== Hit rate (y=1 in top-N) per method, %  ===")
    pivot = res_df.pivot(index="method", columns="top_N", values="hit_rate_pct")
    print(pivot.round(1).to_string())

    print(f"\n=== Recall at N (% of all y=1 in pool captured by top-N), %  ===")
    pivot = res_df.pivot(index="method", columns="top_N", values="recall_at_N_pct")
    print(pivot.round(1).to_string())

    # Markdown
    md = ["# Story A — VUS Triage Scoring with comparison\n\n"]
    md.append(f"VUS pool (val_temporal_extended + val_dvd_strong): {len(all_df)}\n")
    md.append(f"  y=1: {(all_df.y==1).sum()},  y=0: {(all_df.y==0).sum()}\n\n")
    md.append("## Hit rate at top-N (% of top-N picks that are y=1)\n\n")
    md.append("| Method | top-50 | top-100 | top-200 | top-500 | top-1000 |\n")
    md.append("|---|:-:|:-:|:-:|:-:|:-:|\n")
    pivot_hit = res_df.pivot(index="method", columns="top_N", values="hit_rate_pct")
    for m in ["Framework triage_score","Framework p_post","HHL multi-task PLM",
              "REVEL","AlphaMissense","ESM1b rank","CADD"]:
        if m in pivot_hit.index:
            r = pivot_hit.loc[m]
            md.append(f"| {m} | {r.get(50,0):.1f}% | {r.get(100,0):.1f}% | {r.get(200,0):.1f}% | "
                      f"{r.get(500,0):.1f}% | {r.get(1000,0):.1f}% |\n")
    with open(OUT / "23_story_A_comparison.md", "w") as f:
        f.writelines(md)
    print(f"\nWrote {OUT/'23_story_A_comparison.md'}")


if __name__ == "__main__":
    main()
