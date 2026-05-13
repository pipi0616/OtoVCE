"""step5_experiments/10_mechaware_ab.py — Mech-aware vs generic prompt A/B.

Picks 200 random VUS-at-step2 variants from val_temporal_extended (where
the existing pipeline already produced mech-aware PS3/BS3/PS4 strengths).
Re-runs those 200 via DeepSeek-V3 with mech_probs=None (generic prompt).

Compares:
  - PS3 / BS3 / PS4 strength distributions (mech-aware vs generic)
  - cited PMID counts
  - rationale quality (length, has-numerical-OR flag)

OUTPUT:
  step5_experiments/results/10_mechaware_ab.csv
  step5_experiments/results/10_mechaware_ab.md
  step5_experiments/results/10_mechaware_ab.pdf
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

from src.agent.llm_client import LLMClient  # noqa: E402
from src.agent.brnich import evaluate_brnich  # noqa: E402
from src.agent.literature_retriever import retrieve_literature  # noqa: E402

N_SAMPLE = None       # None = run all 1930 VUS+Tier2 across 3 splits
N_WORKERS = 16        # Push concurrency (NCBI key supports 10 req/s)
SEED = 42
ALL_SPLITS = True     # val_temporal + val_holdgene + val_dvd


def has_numeric_or(rationale: str) -> bool:
    """Heuristic: rationale contains OR / replicates / proband counts."""
    if not isinstance(rationale, str):
        return False
    patterns = [
        r"\bOR\s*[≥>=]\s*\d", r"\bn\s*=\s*\d", r"\b\d+\s*replicate",
        r"\b\d+\s*(unrelated\s*)?proband", r"\b\d+\s*(homo|compound)",
        r"p\s*[<≤]\s*0\.\d", r"\d+\s*%\s*(activity|reduction|loss)",
        r"voltage\s*clamp", r"current.*\d+\s*pA",
    ]
    return any(re.search(p, rationale, re.IGNORECASE) for p in patterns)


def parse_pmids(s) -> list[str]:
    if pd.isna(s) or not s:
        return []
    return [p.strip() for p in str(s).replace(";", ",").split(",")
            if p.strip().isdigit()]


def main():
    # === Load mech-aware results — all 3 splits if ALL_SPLITS else val_temporal only ===
    splits = (["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]
              if ALL_SPLITS else ["val_temporal_extended"])
    pieces = []
    for split in splits:
        df_s = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        has_t2 = (df_s.PS3_t2_strength.fillna("none") != "none") | \
                 (df_s.BS3_t2_strength.fillna("none") != "none") | \
                 (df_s.PS4_t2_strength.fillna("none") != "none") | \
                 df_s.PS_t2_rationale.notna()
        sub = df_s[has_t2 & df_s.preliminary_class.eq("VUS")].copy()
        sub["_split"] = split
        pieces.append(sub)
        print(f"  [{split}] VUS+Tier2 variants: {len(sub)}")
    df = pd.concat(pieces, ignore_index=True)
    print(f"Total VUS+Tier2 across {len(splits)} split(s): {len(df)}")

    if N_SAMPLE is not None and N_SAMPLE < len(df):
        sample = df.sample(n=N_SAMPLE, random_state=SEED).reset_index(drop=True)
        print(f"Sampling {len(sample)}")
    else:
        sample = df.copy()
        print(f"Using all {len(sample)} variants")

    # === Load enriched CSV per split for PLM mech (record-only) ===
    enr_pieces = []
    for split in splits:
        enr_p = pd.read_csv(ROOT / "step1_enrich/outputs" / f"enriched_{split}.csv",
                            low_memory=False)
        keep = [c for c in ["gene","protein_change","plm_pred_pb","plm_mech_LOF",
                            "plm_mech_DN","plm_mech_trafficking","plm_mech_transport_LOF"]
                if c in enr_p.columns]
        enr_p = enr_p[keep].drop_duplicates(["gene","protein_change"])
        enr_pieces.append(enr_p)
    enr = pd.concat(enr_pieces, ignore_index=True).drop_duplicates(["gene","protein_change"])
    sample = sample.merge(enr, on=["gene", "protein_change"], how="left")

    out_csv = OUT / "10_mechaware_ab.csv"
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        done = set(zip(existing.gene, existing.protein_change))
        print(f"Resume: {len(done)} already done")
    else:
        existing = pd.DataFrame()
        done = set()

    todo = sample[~sample.apply(
        lambda r: (r.gene, r.protein_change) in done, axis=1)]
    print(f"To run: {len(todo)} variants × 1 generic prompt each")
    if len(todo) == 0:
        print("Nothing to do.")
        return

    llm = LLMClient()
    new_rows: list[dict] = []
    lock = threading.Lock()
    t_start = time.time()

    def _process_one(r):
        try:
            # Retrieve literature (cache via NCBI)
            lit = retrieve_literature(
                gene=r.gene, protein_change=r.protein_change,
                disease_context="hearing loss",
                maxdate="2023/12/31",
            )
            # GENERIC prompt: mech_probs=None
            generic_out = evaluate_brnich(
                gene=r.gene, variant=r.protein_change,
                literature=lit, mech_probs=None, llm_client=llm,
                prompt_version="v2",
            )
            # Existing mech-aware (from CSV)
            mech_in_use = {
                "LOF": float(r.plm_mech_LOF) if pd.notna(r.plm_mech_LOF) else None,
                "DN": float(r.plm_mech_DN) if pd.notna(r.plm_mech_DN) else None,
                "trafficking": float(r.plm_mech_trafficking) if pd.notna(r.plm_mech_trafficking) else None,
                "transport_LOF": float(r.plm_mech_transport_LOF) if pd.notna(r.plm_mech_transport_LOF) else None,
            }
            return {
                "gene": r.gene, "protein_change": r.protein_change,
                # Mech-aware (from existing pipeline)
                "ma_PS3": r.PS3_t2_strength, "ma_BS3": r.BS3_t2_strength,
                "ma_PS4": r.PS4_t2_strength,
                "ma_rationale": str(r.get("PS_t2_rationale", "") or "")[:500],
                "ma_pmids": str(r.get("PS_t2_pmids", "") or ""),
                "ma_n_pmid": len(parse_pmids(r.get("PS_t2_pmids"))),
                "ma_has_numeric": has_numeric_or(r.get("PS_t2_rationale", "")),
                "ma_top_mech": max(mech_in_use, key=lambda k: mech_in_use.get(k, 0) or 0)
                                if any(mech_in_use.values()) else "n/a",
                # Generic
                "g_PS3": generic_out.get("PS3_strength", "none"),
                "g_BS3": generic_out.get("BS3_strength", "none"),
                "g_PS4": generic_out.get("PS4_strength", "none"),
                "g_rationale": str(generic_out.get("rationale", ""))[:500],
                "g_pmids": ",".join(generic_out.get("pmid_cited", [])),
                "g_n_pmid": len(generic_out.get("pmid_cited", [])),
                "g_has_numeric": has_numeric_or(generic_out.get("rationale", "")),
                "n_lit_retrieved": len(lit),
            }
        except Exception as e:
            return {"gene": r.gene, "protein_change": r.protein_change,
                    "error": f"{type(e).__name__}: {str(e)[:200]}"}

    rows = [r for _, r in todo.iterrows()]  # use Series so .get() works
    print(f"Dispatching {len(rows)} across {N_WORKERS} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futs = {pool.submit(_process_one, r): r for r in rows}
        completed = 0
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                new_rows.append(rec)
                completed += 1
                if completed % 20 == 0 or completed == len(rows):
                    el = (time.time() - t_start) / 60
                    print(f"  {completed}/{len(rows)}  elapsed {el:.1f}min", flush=True)
                    df_save = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
                    df_save.to_csv(out_csv, index=False)

    final = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    final.to_csv(out_csv, index=False)
    print(f"\nDone. {len(final)} rows in {out_csv}")

    # Quick summary
    if len(final) and "error" not in final.columns:
        print("\n=== Mech-aware vs Generic Brnich strength agreement ===")
        for col in ["PS3", "BS3", "PS4"]:
            ma = final[f"ma_{col}"].fillna("none")
            g = final[f"g_{col}"].fillna("none")
            agree = (ma == g).sum()
            print(f"  {col}: agreement {agree}/{len(final)} ({100*agree/len(final):.1f}%)")
            ma_strong = (ma.isin(["moderate", "strong", "very_strong"])).sum()
            g_strong = (g.isin(["moderate", "strong", "very_strong"])).sum()
            print(f"     mech-aware ≥mod: {ma_strong}, generic ≥mod: {g_strong}")
        print("\nQuantitative-evidence rate:")
        print(f"  mech-aware: {final.ma_has_numeric.sum()}/{len(final)} "
              f"({100*final.ma_has_numeric.sum()/len(final):.1f}%)")
        print(f"  generic:    {final.g_has_numeric.sum()}/{len(final)} "
              f"({100*final.g_has_numeric.sum()/len(final):.1f}%)")
        print(f"\nMean PMID count:")
        print(f"  mech-aware: {final.ma_n_pmid.mean():.2f}")
        print(f"  generic:    {final.g_n_pmid.mean():.2f}")


if __name__ == "__main__":
    main()
