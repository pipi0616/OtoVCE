"""Story B — Label-error detector with cross-tool consensus.

For each framework very-strong/strong disagreement with y_label, check
whether single predictors AGREE with framework's call (against y_label).

Strong cross-tool consensus = high-confidence label-noise candidate.
Framework alone disagreeing = could be framework error, less compelling.

OUTPUT:
  step5_experiments/results/24_story_B_consensus.csv
  step5_experiments/results/24_story_B_consensus.md
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"


def main():
    # Load disagreements from previous Story B audit
    audit = pd.read_csv(ROOT / "step5_experiments/results/22_story_B_audit.csv")
    print(f"Disagreements to verify: {len(audit)}")

    # Load predictors per split
    pred_data = {}
    for split in ["val_temporal_extended","val_holdgene_otof","val_dvd_strong"]:
        enr = pd.read_csv(ROOT / "step1_enrich/outputs" / f"enriched_{split}.csv", low_memory=False)
        keep = ["gene","protein_change","plm_pred_pb","mv_eve_score","mv_esm1b_rank",
                "mv_primateai_score","final_revel","final_am_score","final_cadd"]
        keep = [c for c in keep if c in enr.columns]
        pred_data[split] = enr[keep].drop_duplicates(["gene","protein_change"])
        # Pull AM and REVEL full from parquet
        parq_p = ROOT / "data/cache" / {
            "val_temporal_extended":"enriched_val_temporal_extended_temporal_clean_with_clean_predictors.parquet",
            "val_holdgene_otof":"enriched_val_holdgene_otof_with_clean_predictors.parquet",
            "val_dvd_strong":"enriched_val_dvd_strong_with_clean_predictors.parquet",
        }[split]
        if parq_p.exists():
            p = pd.read_parquet(parq_p)
            for c in ["mv_am_score_full","mv_revel_score_full","mv_cadd_phred_full"]:
                if c in p.columns:
                    pred_data[split] = pred_data[split].merge(
                        p[["gene","protein_change",c]],
                        on=["gene","protein_change"], how="left")

    # Pejaver thresholds for "predictor agrees with pathogenic"
    P_THRESHOLDS = {
        "plm_pred_pb": 0.5,
        "mv_revel_score_full": 0.773,
        "final_revel": 0.773,
        "mv_am_score_full": 0.564,
        "final_am_score": 0.564,
        "mv_eve_score": 0.5,
        "mv_esm1b_rank": 0.7,
        "mv_primateai_score": 0.803,
        "mv_cadd_phred_full": 25,
        "final_cadd": 25,
    }
    B_THRESHOLDS = {  # below this = predictor agrees benign
        "plm_pred_pb": 0.05,
        "mv_revel_score_full": 0.290,
        "final_revel": 0.290,
        "mv_am_score_full": 0.34,
        "final_am_score": 0.34,
        "mv_eve_score": 0.10,
        "mv_esm1b_rank": 0.30,
        "mv_primateai_score": 0.30,
        "mv_cadd_phred_full": 15,
        "final_cadd": 15,
    }

    # Predictors to query
    predictors = [
        ("HHL PLM", "plm_pred_pb"),
        ("REVEL", "mv_revel_score_full"),
        ("AlphaMissense", "mv_am_score_full"),
        ("EVE", "mv_eve_score"),
        ("ESM1b", "mv_esm1b_rank"),
        ("PrimateAI", "mv_primateai_score"),
        ("CADD", "mv_cadd_phred_full"),
    ]

    rows = []
    for _, r in audit.iterrows():
        if r.split not in pred_data: continue
        pred_df = pred_data[r.split]
        match = pred_df[(pred_df.gene == r.gene) & (pred_df.protein_change == r.protein_change)]
        if len(match) == 0: continue
        pr = match.iloc[0]
        # Direction: framework says "Path" → predictors should agree if score > P_thresh
        framework_says_path = r.dir.startswith("y=0")
        agreements = []
        agree_count = 0
        total_avail = 0
        for name, col in predictors:
            if col not in pr.index: continue
            score = pr[col]
            if pd.isna(score): continue
            total_avail += 1
            P_th = P_THRESHOLDS.get(col)
            B_th = B_THRESHOLDS.get(col)
            if P_th is None: continue
            if framework_says_path:
                # Predictor agrees if score >= P_thresh
                agrees = score >= P_th
                tag = "✓P" if agrees else "B" if score <= B_th else "?"
            else:
                # Framework says benign; predictor agrees if score <= B_thresh
                agrees = score <= B_th
                tag = "✓B" if agrees else "P" if score >= P_th else "?"
            if agrees:
                agree_count += 1
            agreements.append(f"{name}={score:.2f}({tag})")

        rows.append({
            "split": r.split,
            "gene": r.gene,
            "protein_change": r.protein_change,
            "y_label": r.y,
            "framework_class": r.final_class,
            "framework_p_post": r.p_post_step3,
            "direction": r.dir,
            "framework_strong": r.framework_strong,
            "predictors_avail": total_avail,
            "predictors_agreeing_with_framework": agree_count,
            "consensus_pct": 100 * agree_count / max(1, total_avail),
            "predictor_details": " | ".join(agreements),
        })

    res = pd.DataFrame(rows)
    res = res.sort_values("consensus_pct", ascending=False)
    res.to_csv(OUT / "24_story_B_consensus.csv", index=False)

    # Summary
    print(f"\n=== Cross-tool consensus on framework's label-error candidates ===")
    print(f"Total disagreements: {len(res)}")
    print(f"Distribution of predictor consensus % (with framework against y_label):")
    bins = [0, 25, 50, 75, 100, 101]
    bin_labels = ["0-24%", "25-49%", "50-74%", "75-99%", "100%"]
    res["consensus_bin"] = pd.cut(res.consensus_pct, bins=bins, labels=bin_labels, right=False)
    print(res.consensus_bin.value_counts().to_string())

    # By framework strength
    print(f"\n=== Mean predictor consensus by framework confidence ===")
    print(res.groupby("framework_strong").agg(
        n=("consensus_pct","count"),
        mean_consensus=("consensus_pct","mean"),
        n_predictors_avg=("predictors_avail","mean"),
    ).round(2).to_string())

    # Top high-consensus candidates
    print(f"\n=== Top 15 high-consensus label-error candidates ===")
    top = res.head(15)
    print(top[["split","gene","protein_change","y_label","framework_class",
                "framework_p_post","direction","predictors_agreeing_with_framework",
                "predictors_avail","consensus_pct"]].to_string())

    # Markdown
    md = ["# Story B — Label-error detector with cross-tool consensus\n\n"]
    md.append(f"Total framework-vs-y_label disagreements: **{len(res)}**\n\n")
    md.append("Predictor consensus = % of single predictors agreeing with framework's call (against y_label).\n\n")
    md.append("## Distribution\n\n")
    md.append(res.consensus_bin.value_counts().to_markdown())
    md.append("\n\n## Top 15 high-consensus mislabel candidates\n\n")
    md.append("| Split | Gene | p.HGVS | y | Framework | p_post | Dir | Agree/Avail | Consensus |\n")
    md.append("|---|---|---|:-:|:-:|:-:|---|:-:|:-:|\n")
    for _, r in res.head(15).iterrows():
        md.append(f"| {r.split.split('_')[1][:6]} | {r.gene} | {r.protein_change} | "
                  f"{int(r.y_label)} | {r.framework_class} | {r.framework_p_post:.3f} | "
                  f"{r.direction} | {r.predictors_agreeing_with_framework}/{r.predictors_avail} | "
                  f"{r.consensus_pct:.0f}% |\n")
    with open(OUT / "24_story_B_consensus.md", "w") as f:
        f.writelines(md)
    print(f"\nWrote {OUT/'24_story_B_consensus.md'}")


if __name__ == "__main__":
    main()
