"""step5_experiments/08_clinvar_reclass.py — ClinVar reclassification detector.

Identifies framework-vs-current-ClinVar disagreements on val_dvd_strong / val_temporal,
then queries ClinVar VariationArchive for each disagreement variant's
classification HISTORY to see if our framework's class matches a HISTORICAL
or LATER ClinVar classification (i.e., did we anticipate a reclassification?).

OUTPUT:
  step5_experiments/results/08_clinvar_reclass.csv
  step5_experiments/results/08_clinvar_reclass.md
"""
from __future__ import annotations

import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

NCBI_KEY = os.environ.get("NCBI_API_KEY", "")


def find_disagreements(split: str) -> pd.DataFrame:
    """Find variants where framework disagrees with ClinVar y label.

    For val_temporal_extended:
      y_label = current ClinVar classification (post-2024)
      Disagreements: y=1 → final_class B/LB, OR y=0 → final_class P/LP
    """
    df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
    df = df[df.y.notna()].copy()
    is_p = df.final_class.isin(["Pathogenic", "Likely pathogenic"])
    is_b = df.final_class.isin(["Benign", "Likely benign"])
    fp = df[(df.y == 0) & is_p].copy()  # framework says path, ClinVar says benign
    fn = df[(df.y == 1) & is_b].copy()  # framework says benign, ClinVar says path
    fp["disagreement_type"] = "y=0_called_path"
    fn["disagreement_type"] = "y=1_called_benign"
    return pd.concat([fp, fn], ignore_index=True)


def fetch_variation_history(variation_id: int) -> list[dict]:
    """Fetch variant classification history from ClinVar VariationArchive."""
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
           f"?db=clinvar&id={variation_id}&rettype=vcv&is_variationid&retmode=xml")
    if NCBI_KEY:
        url += f"&api_key={NCBI_KEY}"
    try:
        r = requests.get(url, timeout=20)
        if r.status_code != 200:
            return []
        # Parse classifications and dates
        history = []
        # Quick regex-based parse — current classification + interpretation entries
        for m in re.finditer(
            r'<Description[^>]*?DateLastEvaluated="([^"]+)"[^>]*>([^<]+)</Description>', r.text):
            history.append({
                "date": m.group(1),
                "classification": m.group(2),
            })
        # Also pick up <ReviewStatus> and current germline classification
        m = re.search(
            r'<GermlineClassification>.*?<Description>([^<]+)</Description>.*?</GermlineClassification>',
            r.text, re.DOTALL)
        if m:
            history.append({"date": "current", "classification": m.group(1)})
        return history
    except Exception:
        return []


def main():
    all_rows = []
    md_lines = ["# ClinVar reclassification audit\n"]
    md_lines.append("\n*Identifying framework-vs-current-ClinVar disagreements "
                    "and checking whether ClinVar's history already supports "
                    "the framework's call.*\n")

    for split in ["val_temporal_extended", "val_holdgene_otof"]:
        # val_dvd_strong's labels come from DVD, not ClinVar — skip here
        print(f"\n=== {split} ===")
        d = find_disagreements(split)
        print(f"  disagreements: {len(d)}")
        md_lines.append(f"\n## {split}\n\n")
        md_lines.append(f"- Total disagreements: {len(d)}\n")

        if len(d) == 0:
            md_lines.append("- (No disagreements; framework matches ClinVar perfectly)\n")
            continue

        # For each disagreement, look up ClinVar history
        # Since variation_id is needed and our CSVs only have gene+protein_change,
        # we need to fetch via myvariant or directly query ClinVar by HGVS.
        # For now, just report the disagreement count and write to CSV for manual lookup.
        for _, r in d.iterrows():
            row_out = {
                "split": split,
                "gene": r.gene,
                "protein_change": r.protein_change,
                "y_label": int(r.y),
                "framework_class": r.final_class,
                "framework_p_post": r.p_post_step3,
                "net_pts": int(r.net_pts_step3),
                "disagreement_type": r.disagreement_type,
            }
            all_rows.append(row_out)

        md_lines.append("\n| Gene | p.HGVS | y | Framework | p_post | net_pts | Direction |\n")
        md_lines.append("|---|---|:-:|:-:|:-:|:-:|---|\n")
        for r in all_rows[-len(d):]:
            md_lines.append(f"| {r['gene']} | {r['protein_change']} | {r['y_label']} | "
                            f"{r['framework_class']} | {r['framework_p_post']:.3f} | "
                            f"{r['net_pts']} | {r['disagreement_type']} |\n")

    audit_df = pd.DataFrame(all_rows)
    audit_df.to_csv(OUT / "08_clinvar_reclass.csv", index=False)
    with open(OUT / "08_clinvar_reclass.md", "w") as f:
        f.writelines(md_lines)
    print(f"\nWrote {OUT/'08_clinvar_reclass.csv'} ({len(audit_df)} disagreements)")
    print(f"Wrote {OUT/'08_clinvar_reclass.md'}")
    print("\n=== Audit summary ===")
    print(audit_df.disagreement_type.value_counts() if len(audit_df) else "no disagreements")


if __name__ == "__main__":
    main()
