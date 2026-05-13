"""step5_figures/fetch_missing_predictors.py — Fill predictor coverage gaps.

For each val split, identify variants where REVEL / AM / EVE / ESM1b /
PrimateAI / CADD scores are MISSING in the existing parquet/CSV, then
batch-query myvariant.info to fetch them. Writes enriched
`step5_figures/cache/predictors_<split>.csv` with maximally-complete
predictor coverage for downstream figures.

Strategy: query by HGVS p.dot (gene/protein_change) → resolve to RefSeq
NM transcripts via myvariant → batch query dbnsfp fields.

OUTPUT:
  step5_figures/cache/predictors_<split>.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

# myvariant.info HTTP API
MV_URL = "https://myvariant.info/v1/query"

# Fields we want — covers the 6 locked tools + a few extras
DBNSFP_FIELDS = [
    "dbnsfp.revel.score",
    "dbnsfp.alphamissense.score",
    "dbnsfp.alphamissense.rankscore",
    "dbnsfp.cadd.phred",
    "dbnsfp.cadd.raw",
    "dbnsfp.eve.score",
    "dbnsfp.eve.rankscore",
    "dbnsfp.esm1b.score",
    "dbnsfp.esm1b.rankscore",
    "dbnsfp.primateai.score",
    "dbnsfp.primateai.rankscore",
    "dbnsfp.phylop100way_vertebrate.rankscore",
]
FIELDS_PARAM = ",".join(DBNSFP_FIELDS)


def hgvs_p_query(gene: str, pc: str) -> str:
    """Build a myvariant.info query for a gene + p.HGVS."""
    return f'dbnsfp.genename:"{gene}" AND dbnsfp.aapos:* AND dbnsfp.aaref:* AND dbnsfp.aaalt:*'


def fetch_one_variant(gene: str, pc: str, session: requests.Session) -> dict | None:
    """Query myvariant for gene:p.HGVS_short — returns first dbnsfp hit's predictor scores."""
    # Convert p.AlaXxxYyy → AlaXxxYyy already; we use protein_change directly
    q = f'dbnsfp.genename:"{gene}" AND dbnsfp.hgvsp:"p.{pc}"'
    try:
        r = session.get(MV_URL, params={
            "q": q, "fields": FIELDS_PARAM, "size": 1, "species": "human",
        }, timeout=15)
        if r.status_code != 200:
            return None
        data = r.json()
        if data.get("total", 0) == 0 or not data.get("hits"):
            return None
        hit = data["hits"][0]
        dbnsfp = hit.get("dbnsfp", {})
        if isinstance(dbnsfp, list):
            dbnsfp = dbnsfp[0]
        return dbnsfp
    except Exception:
        return None


def extract_scores(dbnsfp: dict | None) -> dict:
    """Pull the relevant scores from a dbnsfp record into flat columns."""
    if not dbnsfp:
        return {}
    def g(*keys):
        v = dbnsfp
        for k in keys:
            if isinstance(v, dict):
                v = v.get(k)
            else:
                return None
        if isinstance(v, list):
            v = v[0] if v else None
        return v

    return {
        "revel":           g("revel", "score"),
        "am_score":        g("alphamissense", "score"),
        "am_rank":         g("alphamissense", "rankscore"),
        "cadd_phred":      g("cadd", "phred"),
        "eve_score":       g("eve", "score"),
        "eve_rank":        g("eve", "rankscore"),
        "esm1b_score":     g("esm1b", "score"),
        "esm1b_rank":      g("esm1b", "rankscore"),
        "primateai_score": g("primateai", "score"),
        "primateai_rank":  g("primateai", "rankscore"),
        "phylop_rank":     g("phylop100way_vertebrate", "rankscore"),
    }


def process_split(split: str, max_variants: int | None = None) -> Path:
    """Fetch full predictor scores for every variant in a split."""
    out_csv = CACHE / f"predictors_{split}.csv"
    s1 = pd.read_csv(ROOT / "step1_enrich/outputs" / f"enriched_{split}.csv",
                     low_memory=False)
    s1 = s1[["gene", "protein_change"]].drop_duplicates()
    if max_variants:
        s1 = s1.head(max_variants)

    # Resume support
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        done = set(zip(existing.gene, existing.protein_change))
        print(f"  [{split}] resume: {len(done)} done")
    else:
        existing = pd.DataFrame()
        done = set()

    todo = s1[~s1.apply(lambda r: (r.gene, r.protein_change) in done, axis=1)]
    print(f"  [{split}] {len(todo)} variants to fetch")

    sess = requests.Session()
    new_rows = []
    t0 = time.time()
    for i, (_, r) in enumerate(todo.iterrows(), 1):
        dbnsfp = fetch_one_variant(r.gene, r.protein_change, sess)
        scores = extract_scores(dbnsfp)
        new_rows.append({"gene": r.gene, "protein_change": r.protein_change, **scores})
        if i % 50 == 0:
            el = time.time() - t0
            eta = el / i * (len(todo) - i) / 60
            print(f"    [{split}] {i}/{len(todo)}  elapsed {el/60:.1f}min  ETA {eta:.1f}min",
                  flush=True)
            # Checkpoint
            df_save = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
            df_save.to_csv(out_csv, index=False)
        time.sleep(0.05)

    df_final = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    df_final.to_csv(out_csv, index=False)
    print(f"  [{split}] ✓ wrote {out_csv} ({len(df_final)} rows)")

    cov = {c: 100 * df_final[c].notna().sum() / len(df_final)
           for c in df_final.columns if c not in ("gene", "protein_change")}
    print(f"    coverage: {cov}")
    return out_csv


def main():
    splits = sys.argv[1:] if len(sys.argv) > 1 else [
        "val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]
    for s in splits:
        process_split(s)


if __name__ == "__main__":
    main()
