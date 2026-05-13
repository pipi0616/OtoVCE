"""analysis/intervar/fetch_dvd.py — Pull InterVar baseline for val_dvd_strong.

DVD variants come with hg19 coordinates (chr/pos/ref_nt/alt_nt) directly,
so we skip the myvariant.info ClinVar-id lookup and call wInterVar directly.

Resume-safe (skips already-done by gene+protein_change).
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")
WV_URL = "http://wintervar.wglab.org/api_new.php"


def _intervar_query(chr_, pos, ref, alt) -> dict | None:
    try:
        r = requests.get(WV_URL, params={
            "queryType": "position",
            "chr": str(chr_).replace("chr", ""),
            "pos": int(pos), "ref": ref, "alt": alt, "build": "hg19",
        }, timeout=15)
        if r.status_code == 200 and r.text.strip():
            try:
                return r.json()
            except Exception:
                return None
    except Exception:
        return None
    return None


def _process(args):
    idx, gene, pc, dvd_id, chr_, pos, ref, alt = args
    out = {
        "gene": gene, "protein_change": pc, "dvd_id": dvd_id,
        "queried_ok": False, "intervar_class": None,
        "chr": chr_, "pos": pos, "ref": ref, "alt": alt,
    }
    iv = _intervar_query(chr_, pos, ref, alt)
    if iv and "Intervar" in iv:
        out["intervar_class"] = iv["Intervar"]
        out["queried_ok"] = True
        for k in ("PVS1","PS1","PS2","PS3","PS4","PM1","PM2","PM3","PM4",
                  "PM5","PM6","PP1","PP2","PP3","PP4","PP5",
                  "BA1","BP1","BP2","BP3","BP4","BP5","BP6","BP7",
                  "BS1","BS2","BS3","BS4"):
            out["iv_" + k] = iv.get(k)
    return out


def main(split: str = "val_dvd_strong"):
    # Step 1 enriched parquet has dvd_id; need to join DVD source for hg19 coords
    enriched = pd.read_parquet(CACHE / f"enriched_{split}_with_clean_predictors.parquet")
    enriched = enriched[enriched.dvd_id.notna()].reset_index(drop=True)
    print(f"[{split}] Total variants (with dvd_id): {len(enriched)}", flush=True)

    dvd_src = pd.read_csv(
        "/Users/pipi/Projects/QAFI_Paper/hearing_agent/step1_enrich/inputs/hearing_data/external/dvd_all_curated.csv",
        usecols=["dvd_id", "chr", "pos", "ref_nt", "alt_nt"], low_memory=False)
    enriched["dvd_id"] = pd.to_numeric(enriched["dvd_id"], errors="coerce")
    dvd_src["dvd_id"] = pd.to_numeric(dvd_src["dvd_id"], errors="coerce")
    merged = enriched.merge(dvd_src.drop_duplicates("dvd_id"), on="dvd_id", how="left")
    merged = merged[merged.chr.notna() & merged.pos.notna()
                    & merged.ref_nt.notna() & merged.alt_nt.notna()].reset_index(drop=True)
    print(f"[{split}] After hg19 coord join: {len(merged)}", flush=True)

    payload = [(i, r.gene, r.protein_change, int(r.dvd_id),
                str(r.chr), int(r.pos), r.ref_nt, r.alt_nt)
               for i, r in enumerate(merged.itertuples())]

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
                results.append(fut.result())
            except Exception:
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
    print(f"\nDone. Total {len(df_out)}  queried_ok={n_ok} "
          f"({100*n_ok/max(1,len(df_out)):.1f}%)", flush=True)
    print(f"Output: {out_path}", flush=True)
    if "intervar_class" in df_out.columns:
        print("InterVar class distribution:")
        print(df_out.intervar_class.value_counts())


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val_dvd_strong"
    main(split=split)
