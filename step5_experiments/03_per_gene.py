"""step5_experiments/03_per_gene.py — Per-gene sens/FPR breakdown.

Top 15 HL genes by variant count on val_temporal_extended (and similar
top-15 on each split). Tests "does the framework only work on a few HL
genes" hypothesis.

OUTPUT:
  step5_experiments/results/03_per_gene.csv
  step5_experiments/results/03_per_gene.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def wilson(s, n):
    if n == 0:
        return float("nan"), 0, 1
    p = s / n
    lo, hi = proportion_confint(s, n, alpha=0.05, method="wilson")
    return p, lo, hi


def gene_table(split: str, top_k: int = 15) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
    df = df[df.y.notna()].copy()
    rows = []
    for gene, sub in df.groupby("gene"):
        y = sub.y.astype(int)
        cls = sub.final_class
        is_p = cls.isin(["Pathogenic", "Likely pathogenic"])
        is_b = cls.isin(["Benign", "Likely benign"])
        TP = int(((y == 1) & is_p).sum())
        FP = int(((y == 0) & is_p).sum())
        FN = int(((y == 1) & is_b).sum())
        n1 = int((y == 1).sum())
        n0 = int((y == 0).sum())
        sens, slo, shi = wilson(TP, n1) if n1 > 0 else (np.nan, 0, 1)
        fpr, flo, fhi = wilson(FP, n0) if n0 > 0 else (np.nan, 0, 1)
        rows.append({
            "split": split, "gene": gene,
            "n_total": len(sub), "n_y=1": n1, "n_y=0": n0,
            "TP": TP, "FP": FP, "FN": FN,
            "sens": sens, "sens_lo": slo, "sens_hi": shi,
            "fpr": fpr, "fpr_lo": flo, "fpr_hi": fhi,
        })
    return pd.DataFrame(rows).sort_values("n_total", ascending=False).head(top_k)


def main():
    all_dfs = []
    for s in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
        gt = gene_table(s, top_k=15)
        all_dfs.append(gt)
    df = pd.concat(all_dfs, ignore_index=True)
    df.to_csv(OUT / "03_per_gene.csv", index=False)

    with open(OUT / "03_per_gene.md", "w") as f:
        f.write("# Per-gene framework metrics (top 15 by variant count)\n\n")
        for split in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
            sub = df[df.split == split]
            if len(sub) == 0:
                continue
            f.write(f"## {split}\n\n")
            f.write("| Gene | N total | y=1 | y=0 | TP | FP | FN | Sens (95% CI) | FPR (95% CI) |\n")
            f.write("|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|\n")
            for _, r in sub.iterrows():
                ci = lambda v, lo, hi: (f"{v*100:.0f}% [{lo*100:.0f},{hi*100:.0f}]"
                                         if not np.isnan(v) else "n/a")
                f.write(f"| {r.gene} | {r['n_total']} | {r['n_y=1']} | {r['n_y=0']} | "
                        f"{r.TP} | {r.FP} | {r.FN} | "
                        f"{ci(r.sens, r.sens_lo, r.sens_hi)} | "
                        f"{ci(r.fpr, r.fpr_lo, r.fpr_hi)} |\n")
            f.write("\n")
    print(df.to_string(index=False))
    print(f"\nWrote {OUT/'03_per_gene.csv'}")
    print(f"Wrote {OUT/'03_per_gene.md'}")


if __name__ == "__main__":
    main()
