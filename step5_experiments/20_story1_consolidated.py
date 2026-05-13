"""Story 1 — 0% FP framework: consolidated headline + 8-tool comparison.

Output:
  step5_experiments/results/20_story1_headline.csv
  step5_experiments/results/20_story1_headline.md
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"


def wilson(s, n):
    if n == 0: return float("nan"), 0, 1
    return s/n, *proportion_confint(s, n, alpha=0.05, method="wilson")


def cls_metrics(y, cls):
    is_p = cls.isin(["Pathogenic","Likely pathogenic"])
    is_b = cls.isin(["Benign","Likely benign"])
    n1, n0 = int((y==1).sum()), int((y==0).sum())
    TP=int(((y==1)&is_p).sum()); FP=int(((y==0)&is_p).sum()); FN=int(((y==1)&is_b).sum())
    sens, sl, sh = wilson(TP, n1)
    fpr,  fl, fh = wilson(FP, n0)
    return dict(sens=sens, sens_lo=sl, sens_hi=sh, fpr=fpr, fpr_lo=fl, fpr_hi=fh,
                TP=TP, FP=FP, FN=FN, n1=n1, n0=n0, N=n1+n0)


def score_metrics(y, score, threshold=0.5):
    pred_p = score >= threshold
    n1, n0 = int((y==1).sum()), int((y==0).sum())
    TP=int(((y==1)&pred_p).sum()); FP=int(((y==0)&pred_p).sum())
    sens, sl, sh = wilson(TP, n1)
    fpr,  fl, fh = wilson(FP, n0)
    auc = roc_auc_score(y, score) if len(set(y))>1 else float("nan")
    pr  = average_precision_score(y, score) if len(set(y))>1 else float("nan")
    return dict(sens=sens, sens_lo=sl, sens_hi=sh, fpr=fpr, fpr_lo=fl, fpr_hi=fh,
                TP=TP, FP=FP, AUC=auc, PR=pr, N=n1+n0)


def main():
    rows = []
    for split in ["val_temporal_extended","val_holdgene_otof","val_dvd_strong"]:
        # === Framework ===
        agg = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        agg = agg[agg.y.notna()]
        y = agg.y.astype(int)

        # Framework continuous (p_post >= 0.5)
        m = score_metrics(y, agg.p_post_step3, 0.5)
        rows.append({"split":split,"method":"Framework v3 (p_post≥0.5)", **m,
                     "FNR":(agg.final_class.isin(["Benign","Likely benign"]) & (y==1)).sum()/max(1,(y==1).sum())})
        # Framework class threshold
        m = cls_metrics(y, agg.final_class)
        m["AUC"] = score_metrics(y, agg.p_post_step3, 0.5)["AUC"]
        m["PR"] = score_metrics(y, agg.p_post_step3, 0.5)["PR"]
        rows.append({"split":split,"method":"Framework v3 (LP+P class threshold)", **m,
                     "FNR":m["FN"]/max(1,m["n1"])})

        # === Single predictors ===
        enr = pd.read_csv(ROOT / "step1_enrich/outputs" / f"enriched_{split}.csv", low_memory=False)
        # Get full predictor cols from parquet for missing AM
        parq_p = ROOT / "data/cache" / {
            "val_temporal_extended": "enriched_val_temporal_extended_temporal_clean_with_clean_predictors.parquet",
            "val_holdgene_otof": "enriched_val_holdgene_otof_with_clean_predictors.parquet",
            "val_dvd_strong": "enriched_val_dvd_strong_with_clean_predictors.parquet",
        }[split]
        if parq_p.exists():
            p = pd.read_parquet(parq_p)
            for c in ["mv_revel_score_full","mv_am_score_full","mv_cadd_phred_full"]:
                if c in p.columns:
                    enr = enr.merge(p[["gene","protein_change",c]],
                                    on=["gene","protein_change"], how="left")
        df = agg.merge(enr[["gene","protein_change"] + [c for c in enr.columns if c not in agg.columns]],
                       on=["gene","protein_change"], how="left")

        for name, col, th in [
            ("HHL multi-task PLM (≥0.95)", "plm_pred_pb", 0.95),
            ("HHL multi-task PLM (≥0.5)",  "plm_pred_pb", 0.5),
            ("REVEL (Pejaver Mod ≥0.773)", "mv_revel_score_full", 0.773),
            ("AlphaMissense (≥0.564)",     "mv_am_score_full",     0.564),
            ("ESM1b rank (≥0.7)",          "mv_esm1b_rank",        0.7),
            ("CADD (≥25)",                 "mv_cadd_phred_full",   25),
        ]:
            if col not in df.columns: continue
            sub = df[df[col].notna()]
            if len(sub) < 0.7 * len(df): continue
            ms = score_metrics(sub.y.astype(int), sub[col], th)
            rows.append({"split":split,"method":name, **ms, "FNR":None})

        # InterVar
        iv_path = ROOT / "data/cache" / f"intervar_baseline_{split}.parquet"
        if iv_path.exists():
            iv = pd.read_parquet(iv_path)
            mg = df.merge(iv[["gene","protein_change","intervar_class"]],
                          on=["gene","protein_change"], how="left")
            sub = mg[mg.intervar_class.notna()]
            if len(sub) > 30:
                m = cls_metrics(sub.y.astype(int), sub.intervar_class)
                rows.append({"split":split,"method":"InterVar", **m,
                             "AUC":None,"PR":None,"FNR":m["FN"]/max(1,m["n1"])})

        # DeepSeek-direct
        ds_paths = list((ROOT / "data/cache").glob(f"llm_only_baseline_{split}_*.parquet"))
        if ds_paths:
            ds = pd.read_parquet(ds_paths[0])
            ds = ds[ds.y.notna()]
            m = cls_metrics(ds.y.astype(int), ds.llm_only_class)
            rows.append({"split":split,"method":"DeepSeek-direct (LLM-only)", **m,
                         "AUC":None,"PR":None,"FNR":m["FN"]/max(1,m["n1"])})

        # Claude-direct (pattern-encoded full)
        cl = pd.read_csv(ROOT / "step5_experiments/results/14_claude_full_pattern.csv")
        cl = cl[cl.split == split]
        if len(cl):
            m = cls_metrics(cl.y.astype(int), cl.claude_class)
            rows.append({"split":split,"method":"Claude-direct (pattern, LLM-only)", **m,
                         "AUC":None,"PR":None,"FNR":m["FN"]/max(1,m["n1"])})

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / "20_story1_headline.csv", index=False)

    # Markdown summary
    md = ["# Story 1 — Headline 8-tool comparison\n"]
    for split in ["val_temporal_extended","val_holdgene_otof","val_dvd_strong"]:
        sub = df_out[df_out.split == split]
        N = sub.iloc[0].N if len(sub) else "?"
        md.append(f"\n## {split} (N={N})\n\n")
        md.append("| Method | N | Sens (95% CI) | FPR (95% CI) | AUC |\n|---|:-:|:-:|:-:|:-:|\n")
        for _, r in sub.iterrows():
            ci_s = f"{r.sens*100:.2f}% [{r.sens_lo*100:.1f},{r.sens_hi*100:.1f}]"
            ci_f = f"{r.fpr*100:.2f}% [{r.fpr_lo*100:.1f},{r.fpr_hi*100:.1f}]"
            auc_str = f"{r.AUC:.4f}" if pd.notna(r.AUC) else "—"
            md.append(f"| {r.method} | {r.N} | {ci_s} | {ci_f} | {auc_str} |\n")
    with open(OUT / "20_story1_headline.md", "w") as f:
        f.writelines(md)
    print("".join(md))
    print(f"\nWrote {OUT/'20_story1_headline.md'}")


if __name__ == "__main__":
    main()
