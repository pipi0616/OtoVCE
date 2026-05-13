"""step5_experiments/05_fp_fn_audit.py — variant-by-variant audit of FPs/FNs.

For each split, lists every False Positive (y=0 but final_class P/LP) and
every False Negative (y=1 but final_class B/LB), with all evidence text
columns so the user can decide which are label noise vs framework bugs.

OUTPUT:
  step5_experiments/results/05_fp_audit_<split>.csv
  step5_experiments/results/05_fn_audit_<split>.csv
  step5_experiments/results/05_audit_summary.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def audit_split(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
    df = df[df.y.notna()]
    y = df.y.astype(int)
    is_p = df.final_class.isin(["Pathogenic", "Likely pathogenic"])
    is_b = df.final_class.isin(["Benign", "Likely benign"])
    fp = df[(y == 0) & is_p].copy()
    fn = df[(y == 1) & is_b].copy()
    show_cols = ["gene", "protein_change", "y", "final_class", "p_post_step3",
                 "net_pts", "net_pts_step3"]
    fired_cols = [c for c in df.columns if c.endswith("_strength")
                  and not c.startswith(("PS3_", "BS3_", "PS4_"))]
    show_cols += fired_cols + ["PS3_t1_strength", "BS3_t1_strength",
                                "PS3_t2_strength", "BS3_t2_strength",
                                "PS4_t2_strength", "PS_t2_rationale"]
    show_cols = [c for c in show_cols if c in df.columns]
    fp = fp[show_cols]
    fn = fn[show_cols]
    fp.to_csv(OUT / f"05_fp_audit_{split}.csv", index=False)
    fn.to_csv(OUT / f"05_fn_audit_{split}.csv", index=False)
    return fp, fn


def main():
    summary_rows = []
    md_lines = ["# FP / FN audit summary\n"]
    for split in ["val_temporal_extended","val_holdgene_otof","val_dvd_strong"]:
        fp, fn = audit_split(split)
        summary_rows.append({"split": split, "n_FP": len(fp), "n_FN": len(fn)})
        md_lines.append(f"\n## {split}\n")
        md_lines.append(f"- **{len(fp)} False Positives** (y=0 → LP/P)\n")
        md_lines.append(f"- **{len(fn)} False Negatives** (y=1 → LB/B)\n")

        if len(fp) and len(fp) <= 30:
            md_lines.append("\n### False Positives\n")
            md_lines.append("| Gene | p.HGVS | net_pts | final_class | p_post | "
                            "Major fired rules |\n|---|---|:-:|:-:|:-:|---|\n")
            for _, r in fp.iterrows():
                fired = []
                for col in r.index:
                    if col.endswith("_strength"):
                        v = str(r.get(col, "none"))
                        if v not in ("none", "nan", ""):
                            fired.append(f"{col.replace('_strength','')}({v})")
                fired_str = ", ".join(fired[:8])
                md_lines.append(f"| {r.gene} | {r.protein_change} | {int(r.net_pts_step3)} | "
                                f"{r.final_class} | {r.p_post_step3:.3f} | {fired_str} |\n")

        if len(fn) and len(fn) <= 50:
            md_lines.append("\n### False Negatives\n")
            md_lines.append("| Gene | p.HGVS | net_pts | final_class | p_post | "
                            "Major fired rules |\n|---|---|:-:|:-:|:-:|---|\n")
            for _, r in fn.iterrows():
                fired = []
                for col in r.index:
                    if col.endswith("_strength"):
                        v = str(r.get(col, "none"))
                        if v not in ("none", "nan", ""):
                            fired.append(f"{col.replace('_strength','')}({v})")
                fired_str = ", ".join(fired[:8])
                md_lines.append(f"| {r.gene} | {r.protein_change} | {int(r.net_pts_step3)} | "
                                f"{r.final_class} | {r.p_post_step3:.3f} | {fired_str} |\n")

    with open(OUT / "05_audit_summary.md", "w") as f:
        f.writelines(md_lines)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nWrote {OUT/'05_audit_summary.md'} and per-split FP/FN CSVs.")


if __name__ == "__main__":
    main()
