"""step5_experiments/01_wilson_ci.py — Wilson 95% CI on headline metrics.

Computes Wilson confidence intervals for:
  - Sensitivity (TP/(TP+FN))
  - False positive rate (FP/(FP+TN))
  - False negative rate (FN/(FN+TP) per ACMG B/LB call)
on each of the 3 main splits, for the FRAMEWORK final classification.

OUTPUT:
  step5_experiments/results/01_wilson_ci.csv  (one row per (split, metric))
  step5_experiments/results/01_wilson_ci.md   (formatted table)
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


def wilson(success: int, total: int) -> tuple[float, float, float]:
    """Returns (point_estimate, lo, hi) Wilson 95% CI."""
    if total == 0:
        return float("nan"), 0.0, 1.0
    p = success / total
    lo, hi = proportion_confint(success, total, alpha=0.05, method="wilson")
    return p, lo, hi


def metrics_for_split(split: str) -> list[dict]:
    df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
    df = df[df.y.notna()]
    y = df.y.astype(int)
    cls = df.final_class
    is_p = cls.isin(["Pathogenic", "Likely pathogenic"])
    is_b = cls.isin(["Benign", "Likely benign"])
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    TP = int(((y == 1) & is_p).sum())
    FP = int(((y == 0) & is_p).sum())
    FN = int(((y == 1) & is_b).sum())
    TN = int(((y == 0) & is_b).sum())
    rows = []
    sens, lo, hi = wilson(TP, n1)
    rows.append({"split": split, "metric": "sensitivity (LP+P / y=1)",
                 "n": f"{TP}/{n1}", "value_pct": f"{sens*100:.2f}",
                 "ci95_lo": f"{lo*100:.2f}", "ci95_hi": f"{hi*100:.2f}"})
    fpr, lo, hi = wilson(FP, n0)
    rows.append({"split": split, "metric": "false positive rate (LP+P / y=0)",
                 "n": f"{FP}/{n0}", "value_pct": f"{fpr*100:.2f}",
                 "ci95_lo": f"{lo*100:.2f}", "ci95_hi": f"{hi*100:.2f}"})
    fnr, lo, hi = wilson(FN, n1)
    rows.append({"split": split, "metric": "false negative rate (LB+B / y=1)",
                 "n": f"{FN}/{n1}", "value_pct": f"{fnr*100:.2f}",
                 "ci95_lo": f"{lo*100:.2f}", "ci95_hi": f"{hi*100:.2f}"})
    spec, lo, hi = wilson(TN, n0)
    rows.append({"split": split, "metric": "specificity (LB+B / y=0)",
                 "n": f"{TN}/{n0}", "value_pct": f"{spec*100:.2f}",
                 "ci95_lo": f"{lo*100:.2f}", "ci95_hi": f"{hi*100:.2f}"})
    return rows


def main():
    all_rows = []
    for split in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
        all_rows.extend(metrics_for_split(split))
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "01_wilson_ci.csv", index=False)

    # Markdown
    with open(OUT / "01_wilson_ci.md", "w") as f:
        f.write("# Wilson 95% CI on headline metrics\n\n")
        for split in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
            sub = df[df.split == split]
            f.write(f"## {split}\n\n")
            f.write("| Metric | TP/N or FP/N | Value | Wilson 95% CI |\n")
            f.write("|---|:-:|:-:|:-:|\n")
            for _, r in sub.iterrows():
                f.write(f"| {r.metric} | {r.n} | **{r.value_pct}%** | "
                        f"[{r.ci95_lo}%, {r.ci95_hi}%] |\n")
            f.write("\n")
    print(df.to_string(index=False))
    print(f"\nWrote {OUT/'01_wilson_ci.csv'}")
    print(f"Wrote {OUT/'01_wilson_ci.md'}")


if __name__ == "__main__":
    main()
