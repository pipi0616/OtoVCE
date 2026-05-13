"""Fetch additional predictor scores from MyVariant.info for all
val_temporal_extended variants. Adds ClinPred, MetaRNN, VEST4, MutPred,
LIST-S2, DEOGEN2, MetaSVM, MetaLR, DANN — all comprehensive predictors
in dbNSFP that have ≥99% coverage on missense variants.

Output: enriched_val_temporal_extended_with_extra_preds.parquet
"""
from __future__ import annotations
import re
import time
from pathlib import Path

import pandas as pd
import requests

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")
PREDICTOR_FIELDS = [
    'dbnsfp.clinpred.score',
    'dbnsfp.metarnn.score',
    'dbnsfp.vest4.score',
    'dbnsfp.mutpred.score',
    'dbnsfp.list-s2.score',
    'dbnsfp.deogen2.score',
    'dbnsfp.metasvm.score',
    'dbnsfp.metalr.score',
    'dbnsfp.dann.score',
]


def get_clinvar_coords(variation_id: int):
    """Fetch GRCh37 coords from ClinVar."""
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=clinvar&id={variation_id}&rettype=vcv&is_variationid&retmode=xml"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            m = re.search(r'<SequenceLocation Assembly="GRCh37"[^>]*?Chr="([^"]+)"[^>]*?positionVCF="(\d+)"[^>]*?referenceAlleleVCF="([^"]+)"[^>]*?alternateAlleleVCF="([^"]+)"', r.text)
            if m:
                return m.group(1), int(m.group(2)), m.group(3), m.group(4)
    except Exception:
        pass
    return None


def myvariant_query_batch(variant_ids: list[str], fields: str = 'dbnsfp') -> list[dict]:
    """Batch POST to MyVariant.info."""
    url = "https://myvariant.info/v1/variant"
    payload = {"ids": variant_ids, "fields": fields, "assembly": "hg19"}
    r = requests.post(url, json=payload, timeout=60)
    if r.status_code == 200:
        return r.json()
    return []


def parse_score(field):
    """Convert score (which may be list/dict/scalar) to float (max if list)."""
    if field is None:
        return None
    if isinstance(field, dict):
        s = field.get('score')
        return parse_score(s)
    if isinstance(field, list):
        vals = [parse_score(x) for x in field if x is not None]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None
    if isinstance(field, str):
        try: return float(field)
        except: return None
    if isinstance(field, (int, float)):
        return float(field)
    return None


def main():
    en = pd.read_parquet(CACHE / "enriched_val_temporal_extended_with_hhl_and_clean_predictors.parquet")
    print(f"Total variants: {len(en)}")
    en = en.dropna(subset=['variation_id']).copy()
    en['variation_id'] = en['variation_id'].astype(int)

    # Step 1: get genomic coords (cache locally) — parallel via ThreadPoolExecutor
    coords_path = "/tmp/val_temporal_grch37_coords.csv"
    cached = pd.read_csv(coords_path) if Path(coords_path).exists() else pd.DataFrame()
    cached_ids = set(cached.variation_id.astype(int).tolist()) if len(cached) else set()
    print(f"Cached coords: {len(cached_ids)}")

    todo = en[~en.variation_id.isin(cached_ids)]
    print(f"To fetch: {len(todo)}")
    if len(todo) > 0:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        def fetch_one(vid):
            c = get_clinvar_coords(int(vid))
            if c:
                return {'variation_id': int(vid), 'chrom': c[0], 'pos': c[1], 'ref': c[2], 'alt': c[3]}
            return None
        rows = list(cached.to_dict('records')) if len(cached) else []
        with ThreadPoolExecutor(max_workers=16) as ex:
            futures = {ex.submit(fetch_one, vid): vid for vid in todo.variation_id}
            for i, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                if r:
                    rows.append(r)
                if i % 100 == 0:
                    print(f"  fetched {i}/{len(todo)} (total {len(rows)})", flush=True)
                    pd.DataFrame(rows).to_csv(coords_path, index=False)
        coords_df = pd.DataFrame(rows)
        coords_df.to_csv(coords_path, index=False)
    print(f"Have GRCh37 coords for {len(coords_df)}/{len(en)}")

    # Step 2: query MyVariant in batches of 200
    fields_csv = ','.join(PREDICTOR_FIELDS)
    batch_size = 200
    all_results = {}
    variant_ids = [f"chr{r.chrom}:g.{r.pos}{r.ref}>{r.alt}" for r in coords_df.itertuples()]
    for i in range(0, len(variant_ids), batch_size):
        batch = variant_ids[i:i+batch_size]
        results = myvariant_query_batch(batch, fields=fields_csv)
        for vr in results:
            vid = vr.get('query', vr.get('_id', ''))
            db = vr.get('dbnsfp', {})
            all_results[vid] = {
                'clinpred': parse_score(db.get('clinpred')),
                'metarnn': parse_score(db.get('metarnn')),
                'vest4': parse_score(db.get('vest4')),
                'mutpred': parse_score(db.get('mutpred')),
                'list_s2': parse_score(db.get('list-s2')),
                'deogen2': parse_score(db.get('deogen2')),
                'metasvm': parse_score(db.get('metasvm')),
                'metalr': parse_score(db.get('metalr')),
                'dann': parse_score(db.get('dann')),
            }
        print(f"  batch {i//batch_size + 1}/{(len(variant_ids)+batch_size-1)//batch_size} done ({len(all_results)} total)", flush=True)
        time.sleep(0.5)

    # Step 3: merge back to enriched parquet
    coords_df['variant_id_hgvs'] = [f"chr{r.chrom}:g.{r.pos}{r.ref}>{r.alt}" for r in coords_df.itertuples()]
    extra = pd.DataFrame([{'variant_id_hgvs': k, **v} for k, v in all_results.items()])
    coords_df = coords_df.merge(extra, on='variant_id_hgvs', how='left')
    en2 = en.merge(coords_df[['variation_id'] + list(extra.columns[1:])], on='variation_id', how='left')

    en2.to_parquet(CACHE / "enriched_val_temporal_extended_with_extra_preds.parquet", index=False)
    print(f"\nSaved to enriched_val_temporal_extended_with_extra_preds.parquet")
    print(f"Coverage of new predictors:")
    for col in ['clinpred','metarnn','vest4','mutpred','list_s2','deogen2','metasvm','metalr','dann']:
        if col in en2.columns:
            n = en2[col].notna().sum()
            print(f"  {col:12s}: {n}/{len(en2)} = {100*n/len(en2):.1f}%")


if __name__ == '__main__':
    main()
