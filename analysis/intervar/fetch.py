"""analysis/intervar/fetch.py — Pull InterVar baseline classifications.

For each variant in val_temporal_extended, query wInterVar
(http://wintervar.wglab.org/api_new.php) using hg19 coordinates
derived from myvariant.info (assembly=hg19).

INPUT:
  data/cache/enriched_val_temporal_extended_temporal_clean.parquet
    (Step 1 enrich output; we use rows with non-null variation_id)

OUTPUT:
  data/cache/intervar_baseline_val_temporal_extended.parquet
  Columns: gene, protein_change, variation_id, queried_ok,
           intervar_class, chr, pos, ref, alt,
           iv_PVS1, iv_PS1, ..., iv_BP7  (all 28 ACMG codes, 0-4 strength)

Usage (from project root):
  python analysis/intervar/fetch.py

Resume-safe: re-running skips already-done variants by (gene, pc).
~1885 variants, 8 workers, ~10-15 min wall time.

Note: data file already exists from 2026-04-29 run. To re-fetch from
scratch, delete data/cache/intervar_baseline_val_temporal_extended.parquet
"""
from __future__ import annotations
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")
MV_URL = "https://myvariant.info/v1/query"
WV_URL = "http://wintervar.wglab.org/api_new.php"


def _hg19_coords_from_clinvar_id(vid: int) -> dict | None:
    """Query myvariant.info for hg19 coordinates given a ClinVar variation_id."""
    try:
        r = requests.get(MV_URL, params={
            "q": f"clinvar.variant_id:{vid}",
            "fields": "clinvar.hg19,clinvar.alt,clinvar.ref,clinvar.chrom,_id",
            "assembly": "hg19", "size": 1,
        }, timeout=15)
        hits = r.json().get("hits", [])
        if not hits:
            return None
        h = hits[0]
        cv = h.get("clinvar", {})
        chrom = cv.get("chrom")
        ref = cv.get("ref")
        alt = cv.get("alt")
        hg19_obj = cv.get("hg19", {})
        pos = hg19_obj.get("start") if isinstance(hg19_obj, dict) else None
        if chrom and pos and ref and alt:
            return {"chr": str(chrom), "pos": int(pos), "ref": ref, "alt": alt}
    except Exception:
        pass
    return None


def _intervar_query(chr: str, pos: int, ref: str, alt: str) -> dict | None:
    chr_ = chr
    """Hit wInterVar API for a single coordinate."""
    try:
        r = requests.get(WV_URL, params={
            "queryType": "position",
            "chr": str(chr_).replace("chr", ""),
            "pos": pos, "ref": ref, "alt": alt, "build": "hg19",
        }, timeout=15)
        if r.status_code == 200 and r.text.strip():
            try:
                return r.json()
            except Exception:
                pass
    except Exception:
        pass
    return None


def _process(args) -> dict:
    idx, gene, pc, vid = args
    out = {"gene": gene, "protein_change": pc, "variation_id": vid,
           "queried_ok": False, "intervar_class": None,
           "chr": None, "pos": None, "ref": None, "alt": None}
    coords = _hg19_coords_from_clinvar_id(vid)
    if not coords:
        return out
    out.update(coords)
    iv = _intervar_query(**coords)
    if iv and "Intervar" in iv:
        out["intervar_class"] = iv["Intervar"]
        out["queried_ok"] = True
        for k in ("PVS1","PS1","PS2","PS3","PS4","PM1","PM2","PM3","PM4",
                  "PM5","PM6","PP1","PP2","PP3","PP4","PP5",
                  "BA1","BP1","BP2","BP3","BP4","BP5","BP6","BP7",
                  "BS1","BS2","BS3","BS4"):
            out["iv_" + k] = iv.get(k)
    return out


def main(split: str = "val_temporal_extended"):
    # Pick enriched parquet by split (use temporal_clean for val_temporal)
    if split == "val_temporal_extended":
        src = CACHE / "enriched_val_temporal_extended_temporal_clean.parquet"
    else:
        src = CACHE / f"enriched_{split}.parquet"
    enriched = pd.read_parquet(src)
    enriched = enriched[enriched.variation_id.notna()].reset_index(drop=True)
    print(f"[{split}] Total variants to query: {len(enriched)}", flush=True)

    payload = [(i, r.gene, r.protein_change, int(r.variation_id))
               for i, r in enumerate(enriched.itertuples())]

    out_path = CACHE / f"intervar_baseline_{split}.parquet"
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        done = set(zip(existing.gene, existing.protein_change))
        print(f"Resume: {len(done)} already done", flush=True)
        payload = [p for p in payload if (p[1], p[2]) not in done]
        results = existing.to_dict("records")
    else:
        results = []
    print(f"To process: {len(payload)}", flush=True)

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_process, p): p for p in payload}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
                results.append(rec)
            except Exception as e:
                pass
            if i % 100 == 0:
                elapsed = (time.time() - t_start) / 60
                rate = i / max(elapsed, 0.01)
                eta = (len(payload) - i) / max(rate, 0.001)
                print(f"  {i}/{len(payload)}  elapsed {elapsed:.1f}min  ETA {eta:.1f}min",
                      flush=True)
                pd.DataFrame(results).to_parquet(out_path, index=False)

    df_out = pd.DataFrame(results)
    df_out.to_parquet(out_path, index=False)
    n_ok = df_out.queried_ok.sum() if "queried_ok" in df_out.columns else 0
    print(f"\nDone. Total {len(df_out)}  queried_ok={n_ok}  "
          f"({100*n_ok/max(1,len(df_out)):.1f}%)", flush=True)
    print(f"Output: {out_path}", flush=True)
    if "intervar_class" in df_out.columns:
        print("InterVar class distribution:")
        print(df_out.intervar_class.value_counts())


if __name__ == "__main__":
    import sys
    split = sys.argv[1] if len(sys.argv) > 1 else "val_temporal_extended"
    main(split=split)
