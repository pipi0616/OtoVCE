"""Chapter D — Strict re-run with publication-date filter on val_holdgene_otof.

Re-run Tier-2 LLM Brnich evaluation on the 4 missense DFNB9 variants with
maxdate=2023/12/31 to exclude post-cutoff trial-era papers, then check if
classifications hold.

Variants: Arg1583Cys, Glu1700Gln, Arg1583His, Pro1825Ala
(6 nonsense don't need LLM — PVS1 directly fires)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "results"

from src.agent.llm_client import LLMClient
from src.agent.brnich import evaluate_brnich
from src.agent.literature_retriever import retrieve_literature

VARIANTS = [
    ("OTOF", "Arg1583Cys"),
    ("OTOF", "Glu1700Gln"),
    ("OTOF", "Arg1583His"),
    ("OTOF", "Pro1825Ala"),
]
MAXDATE = "2023/12/31"  # strict pre-2024 cutoff


def main():
    llm = LLMClient()
    rows = []
    for gene, pc in VARIANTS:
        print(f"\n=== {gene} {pc} (strict pre-{MAXDATE}) ===")
        # Retrieve literature with date filter
        lit = retrieve_literature(
            gene=gene, protein_change=pc,
            disease_context="hearing loss",
            maxdate=MAXDATE,
        )
        n_pmids = len(lit)
        pmids_retrieved = ",".join(str(p.get("pmid", "")) for p in lit if p.get("pmid"))
        print(f"  Retrieved {n_pmids} PMIDs (pre-{MAXDATE}): {pmids_retrieved[:200]}")

        # Run Brnich evaluator (no mech_probs since we don't have PLM mech easily here)
        try:
            out = evaluate_brnich(gene=gene, variant=pc, literature=lit,
                                  mech_probs=None, llm_client=llm,
                                  prompt_version="v2")
            ps3 = out.get("PS3_strength", "none")
            bs3 = out.get("BS3_strength", "none")
            ps4 = out.get("PS4_strength", "none")
            rationale = out.get("rationale", "")[:500]
            cited = ",".join(out.get("pmid_cited", []))
        except Exception as e:
            ps3 = bs3 = ps4 = "ERROR"
            rationale = f"Error: {e}"
            cited = ""
        print(f"  PS3: {ps3}, BS3: {bs3}, PS4: {ps4}")
        print(f"  Cited PMIDs: {cited}")
        print(f"  Rationale: {rationale[:200]}")

        rows.append({
            "gene": gene, "protein_change": pc,
            "n_pmids_retrieved": n_pmids,
            "pmids_retrieved": pmids_retrieved,
            "PS3_strict": ps3, "BS3_strict": bs3, "PS4_strict": ps4,
            "cited_strict": cited,
            "rationale_strict": rationale,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "26_chapter_D_strict_rerun.csv", index=False)
    print(f"\nWrote {OUT/'26_chapter_D_strict_rerun.csv'}")

    # Compare strict vs original
    print("\n" + "="*80)
    print("STRICT vs ORIGINAL comparison")
    print("="*80)
    orig = pd.read_csv(ROOT / "step3_llm/outputs/aggregated_val_holdgene_otof.csv")
    orig = orig[orig.protein_change.isin([v for _, v in VARIANTS])].drop_duplicates("protein_change")
    for _, sr in df.iterrows():
        o = orig[orig.protein_change == sr.protein_change].iloc[0]
        print(f"\n{sr.protein_change}:")
        print(f"  ORIGINAL  PS3={o.PS3_t2_strength}  BS3={o.BS3_t2_strength}  PS4={o.PS4_t2_strength}  PMIDs={str(o.PS_t2_pmids)[:100]}")
        print(f"  STRICT    PS3={sr.PS3_strict}     BS3={sr.BS3_strict}     PS4={sr.PS4_strict}        PMIDs={sr.cited_strict[:100]}")


if __name__ == "__main__":
    main()
