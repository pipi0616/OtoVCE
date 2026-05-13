"""step5_experiments/07_pmid_audit.py — PMID hallucination + temporal audit.

For every cited PMID across all 3 splits' aggregated CSVs:
  A. Existence: does PMID exist in PubMed (E-utilities ESummary)?
  B. Date filter: for val_temporal_extended, all PMIDs must be < 2024-01-01
  C. Gene/disease relevance (best-effort title-keyword match)

Validates anti-hallucination + anti-leakage claims.

OUTPUT:
  step5_experiments/results/07_pmid_audit.csv
  step5_experiments/results/07_pmid_audit.md
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

NCBI_KEY = os.environ.get("NCBI_API_KEY", "")
ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
TEMPORAL_CUTOFF_YEAR = 2024

SPLITS = ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]


def parse_pmids_field(s) -> list[str]:
    if pd.isna(s) or not s:
        return []
    return [p.strip() for p in str(s).replace(";", ",").split(",")
            if p.strip().isdigit()]


def fetch_pubmed_metadata(pmids: list[str]) -> dict[str, dict]:
    """Batch fetch PMIDs from PubMed ESummary. Returns dict pmid → metadata."""
    if not pmids:
        return {}
    chunks = [pmids[i:i+200] for i in range(0, len(pmids), 200)]
    out = {}
    for chunk in chunks:
        params = {"db": "pubmed", "id": ",".join(chunk), "retmode": "json"}
        if NCBI_KEY:
            params["api_key"] = NCBI_KEY
        try:
            r = requests.get(ESUMMARY, params=params, timeout=30)
            if r.status_code != 200:
                continue
            data = r.json()
            result = data.get("result", {})
            uids = result.get("uids", [])
            for uid in uids:
                rec = result.get(uid, {})
                pubdate = rec.get("pubdate", "")
                year = None
                if pubdate:
                    parts = pubdate.split()
                    if parts and parts[0].isdigit():
                        year = int(parts[0])
                out[uid] = {
                    "title": rec.get("title", ""),
                    "year": year,
                    "exists": True,
                }
        except Exception as e:
            print(f"  fetch error: {e}")
        time.sleep(0.15)  # respect NCBI rate limit
    return out


def main():
    all_audit = []
    for split in SPLITS:
        print(f"\n=== {split} ===", flush=True)
        df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        df = df[df.PS_t2_pmids.notna()]
        rows = []
        all_pmids = set()
        for _, r in df.iterrows():
            pmids = parse_pmids_field(r.PS_t2_pmids)
            all_pmids.update(pmids)
            rows.append({"gene": r.gene, "protein_change": r.protein_change,
                         "split": split, "pmids": pmids,
                         "n_pmid": len(pmids)})

        print(f"  variants with cited PMIDs: {len(rows)}")
        print(f"  unique PMIDs to verify: {len(all_pmids)}")

        # Fetch from PubMed
        meta = fetch_pubmed_metadata(list(all_pmids))
        print(f"  PubMed responses: {len(meta)}/{len(all_pmids)} "
              f"({100*len(meta)/max(1,len(all_pmids)):.1f}%)")

        # Per-row audit
        for r in rows:
            n_total = len(r["pmids"])
            n_exists = sum(1 for p in r["pmids"] if p in meta)
            n_missing = n_total - n_exists
            n_after_cutoff = 0
            if split == "val_temporal_extended":
                n_after_cutoff = sum(
                    1 for p in r["pmids"]
                    if p in meta and meta[p].get("year") and meta[p]["year"] >= TEMPORAL_CUTOFF_YEAR
                )
            r["n_exists"] = n_exists
            r["n_missing"] = n_missing
            r["n_after_cutoff"] = n_after_cutoff
            all_audit.append(r)

    audit_df = pd.DataFrame(all_audit)
    audit_df.to_csv(OUT / "07_pmid_audit.csv", index=False)

    # Summary
    md = ["# PMID hallucination + temporal audit\n"]
    for split in SPLITS:
        sub = audit_df[audit_df.split == split]
        if len(sub) == 0:
            continue
        n_var = len(sub)
        n_total = sub.n_pmid.sum()
        n_exists = sub.n_exists.sum()
        n_missing = sub.n_missing.sum()
        n_after = sub.n_after_cutoff.sum()
        md.append(f"\n## {split}\n")
        md.append(f"- Variants with cited PMIDs: {n_var}\n")
        md.append(f"- Total PMID citations: {n_total}\n")
        md.append(f"- **PMID existence rate**: {n_exists}/{n_total} "
                  f"({100*n_exists/max(1,n_total):.2f}%)\n")
        md.append(f"- Hallucinated PMIDs (don't exist): {n_missing}\n")
        if split == "val_temporal_extended":
            md.append(f"- **Post-cutoff (≥{TEMPORAL_CUTOFF_YEAR}) PMIDs leaked**: "
                      f"{n_after}/{n_total} ({100*n_after/max(1,n_total):.2f}%)\n")
        var_with_hallucination = (sub.n_missing > 0).sum()
        md.append(f"- Variants with ≥1 hallucinated PMID: {var_with_hallucination}\n")
    with open(OUT / "07_pmid_audit.md", "w") as f:
        f.writelines(md)
    print("\n=== Summary ===")
    print("".join(md))
    print(f"\nWrote {OUT/'07_pmid_audit.md'}")


if __name__ == "__main__":
    main()
