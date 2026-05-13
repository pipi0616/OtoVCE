"""analysis/mave_kcnq4/debate_mave.py — Run multi-agent debate on KCNQ4 MAVE
variants via DeepSeek API, output continuous p_pathogenic for Spearman vs MAVE.

Usage:
  python analysis/mave_kcnq4/debate_mave.py --n 5         # debug: first 5
  python analysis/mave_kcnq4/debate_mave.py --all         # all 4085 variants
  python analysis/mave_kcnq4/debate_mave.py --start 0 --end 100  # range
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from step3_llm.agent.debate import debate_variant
from step3_llm.agent.llm_client import LLMClient


STEP1 = ROOT / "step1_enrich/outputs/enriched_val_mave_kcnq4.csv"
STEP2 = ROOT / "step2_rules/outputs/rules_fired_val_mave_kcnq4.csv"
MAVE  = ROOT / "step1_enrich/inputs/hearing_data/splits/val_mave_kcnq4.csv"
OUT_DIR = ROOT / "analysis/mave_kcnq4/outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSONL = OUT_DIR / "debate_mave_kcnq4.jsonl"


def load_variants() -> pd.DataFrame:
    s1 = pd.read_csv(STEP1)
    s2 = pd.read_csv(STEP2)
    df = s2.merge(
        s1[[c for c in [
            "gene", "protein_change", "aa_pos", "final_revel", "final_cadd",
            "final_am_score", "plm_pred_pb", "mv_eve_score", "mv_esm1b_score",
            "mv_phylop_score", "final_maf", "mv_gnomad_hom_total"
        ] if c in s1.columns]],
        on=["gene", "protein_change"], how="left",
    )
    mave = pd.read_csv(MAVE)[["gene", "protein_change", "mave_score"]]
    df = df.merge(mave, on=["gene", "protein_change"], how="left")
    return df


def already_done() -> set[str]:
    if not OUT_JSONL.exists():
        return set()
    done = set()
    with open(OUT_JSONL) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    v = r.get("variant", {})
                    done.add(f"{v.get('gene')}_{v.get('protein_change')}")
                except Exception:
                    pass
    return done


def process_one(row: dict, llm: LLMClient) -> dict:
    try:
        out = debate_variant(row, llm, mode="mave")
        out["mave_score"] = float(row["mave_score"]) if pd.notna(row.get("mave_score")) else None
        return out
    except Exception as e:
        return {
            "variant": {
                "gene": row.get("gene"),
                "protein_change": row.get("protein_change"),
            },
            "error": f"{type(e).__name__}: {str(e)[:200]}",
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=None, help="debug: first N variants")
    p.add_argument("--all", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    df = load_variants()
    print(f"Loaded {len(df)} variants from val_mave_kcnq4")

    if args.n:
        df = df.head(args.n)
    elif not args.all:
        df = df.iloc[args.start: args.end] if args.end else df.iloc[args.start:]
    print(f"Processing {len(df)} variants")

    done = already_done()
    print(f"Resume: {len(done)} already done; {len(df) - len([k for k in (f'{r.gene}_{r.protein_change}' for _, r in df.iterrows()) if k in done])} to do")

    todo = df[~df.apply(lambda r: f"{r.gene}_{r.protein_change}" in done, axis=1)]
    print(f"Effective todo: {len(todo)}")

    import threading
    llm = LLMClient()
    out_handle = open(OUT_JSONL, "a")
    write_lock = threading.Lock()

    t_start = time.time()
    n_done = 0
    rows_to_process = [r.to_dict() for _, r in todo.iterrows()]
    print(f"Submitting {len(rows_to_process)} rows to executor (workers={args.workers}) ...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_one, r, llm): r for r in rows_to_process}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception as e:
                src = futs[fut]
                res = {"variant": {"gene": src.get("gene"), "protein_change": src.get("protein_change")},
                       "error": f"FUT_ERR {type(e).__name__}: {e}"}
            with write_lock:
                out_handle.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                out_handle.flush()
            n_done += 1
            if i % 25 == 0 or i == len(rows_to_process):
                elapsed = (time.time() - t_start) / 60
                rate = i / max(elapsed, 0.01)
                eta = (len(rows_to_process) - i) / max(rate, 0.001)
                print(f"  {i}/{len(rows_to_process)}  elapsed {elapsed:.1f} min  ETA {eta:.1f} min", flush=True)
    out_handle.close()

    elapsed = (time.time() - t_start) / 60
    print(f"\nDone. {n_done} new variants debated in {elapsed:.1f} min")
    print(f"Output: {OUT_JSONL}")


if __name__ == "__main__":
    main()
