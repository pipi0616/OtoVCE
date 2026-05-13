"""step5_experiments/02_subgroup_AD_AR_XL.py — Inheritance-mode subgroup.

Breaks down sens/FPR by inheritance mode (AD / AR / X-linked) on each
split. Tests robustness: does the framework only work on AR HL genes
(where the HL multi-task PLM was trained on more data)?

Inheritance mode is loaded from src.rules.gene_inheritance.

OUTPUT:
  step5_experiments/results/02_subgroup.csv
  step5_experiments/results/02_subgroup.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rules.gene_inheritance import inheritance_of  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def wilson(s, n):
    if n == 0:
        return float("nan"), 0, 1
    p = s / n
    lo, hi = proportion_confint(s, n, alpha=0.05, method="wilson")
    return p, lo, hi


def cls_metrics(y, cls):
    is_p = cls.isin(["Pathogenic", "Likely pathogenic"])
    is_b = cls.isin(["Benign", "Likely benign"])
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    TP = int(((y == 1) & is_p).sum())
    FP = int(((y == 0) & is_p).sum())
    FN = int(((y == 1) & is_b).sum())
    sens, slo, shi = wilson(TP, n1)
    fpr, flo, fhi = wilson(FP, n0)
    fnr, nlo, nhi = wilson(FN, n1)
    return {"n_y=1": n1, "n_y=0": n0,
            "TP": TP, "FP": FP, "FN": FN,
            "sens": sens, "sens_lo": slo, "sens_hi": shi,
            "fpr": fpr, "fpr_lo": flo, "fpr_hi": fhi,
            "fnr": fnr, "fnr_lo": nlo, "fnr_hi": nhi}


def process(split: str) -> list[dict]:
    df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
    df = df[df.y.notna()].copy()
    df["inheritance"] = df.gene.apply(inheritance_of)
    rows = []
    for mode in ["AR", "AD", "XL", "AR/AD", "syndromic", "unknown"]:
        sub = df[df.inheritance == mode]
        if len(sub) == 0:
            continue
        m = cls_metrics(sub.y.astype(int), sub.final_class)
        rows.append({"split": split, "mode": mode, "n_total": len(sub), **m})
    # All combined for reference
    m = cls_metrics(df.y.astype(int), df.final_class)
    rows.append({"split": split, "mode": "ALL", "n_total": len(df), **m})
    return rows


def main():
    all_rows = []
    for s in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
        all_rows.extend(process(s))
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "02_subgroup.csv", index=False)

    with open(OUT / "02_subgroup.md", "w") as f:
        f.write("# Subgroup analysis — inheritance mode (AD / AR / X-linked)\n\n")
        for split in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
            sub = df[df.split == split]
            f.write(f"## {split}\n\n")
            f.write("| Mode | N total | y=1 | y=0 | Sens (95% CI) | FPR (95% CI) | FNR (95% CI) |\n")
            f.write("|---|:-:|:-:|:-:|:-:|:-:|:-:|\n")
            for _, r in sub.iterrows():
                ci = lambda v, lo, hi: f"{v*100:.1f}% [{lo*100:.1f},{hi*100:.1f}]"
                f.write(f"| {r['mode']} | {r['n_total']} | {r['n_y=1']} | {r['n_y=0']} | "
                        f"{ci(r.sens, r.sens_lo, r.sens_hi)} | "
                        f"{ci(r.fpr, r.fpr_lo, r.fpr_hi)} | "
                        f"{ci(r.fnr, r.fnr_lo, r.fnr_hi)} |\n")
            f.write("\n")
    print(df.to_string(index=False))
    print(f"\nWrote {OUT/'02_subgroup.csv'}")
    print(f"Wrote {OUT/'02_subgroup.md'}")


if __name__ == "__main__":
    main()
