"""analysis/mave_kcnq4/biochem_run.py — Scaled biochem-aware LLM runner for KCNQ4 MAVE.

Reuses the prompt builder from biochem_test.py. Loads parquet (full predictors),
samples N variants, runs DeepSeek API in parallel, writes JSONL.

Usage:
  python analysis/mave_kcnq4/biochem_run.py --n 1000 --seed 42 --workers 8
  python analysis/mave_kcnq4/biochem_run.py --all
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis/mave_kcnq4"))

from biochem_test import biochem_prompt  # noqa: E402
from step3_llm.agent.llm_client import LLMClient  # noqa: E402

PARQUET = ROOT / "data/cache/enriched_val_mave_kcnq4_with_clean_predictors.parquet"
MAVE = ROOT / "step1_enrich/inputs/hearing_data/splits/val_mave_kcnq4.csv"
SEQS = Path("/Users/pipi/Projects/QAFI_Paper/hearing/data/features/gene_sequences.csv")
OUT_DIR = ROOT / "analysis/mave_kcnq4/outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> tuple[pd.DataFrame, str]:
    s1 = pd.read_parquet(PARQUET)
    cols = ["gene", "protein_change",
            "mv_revel_score_full", "mv_cadd_phred_full", "mv_am_score_full",
            "mv_eve_score", "mv_esm1b_score", "mv_phylop_score", "final_maf"]
    df = s1[cols].copy()
    mave = pd.read_csv(MAVE)[["gene", "protein_change", "mave_score"]]
    df = df.merge(mave, on=["gene", "protein_change"])
    seqs = pd.read_csv(SEQS).set_index("gene")
    kcnq4_seq = seqs.loc["KCNQ4", "sequence"]
    return df, kcnq4_seq


def already_done(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done = set()
    with open(out_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done.add(r.get("protein_change", ""))
            except Exception:
                pass
    return done


def process_one(row: dict, seq: str, llm: LLMClient) -> dict:
    pc = row["protein_change"]
    try:
        sys_p, usr_p = biochem_prompt(row, seq)
        out = llm.call_json(system=sys_p, user=usr_p, max_tokens=600, temperature=0.3)
        return {
            "protein_change": pc,
            "mave_score": float(row["mave_score"]) if pd.notna(row.get("mave_score")) else None,
            "p_pathogenic": out.get("p_pathogenic"),
            "biochem_reasoning": out.get("biochem_reasoning", ""),
            "key_signals": out.get("key_signals", []),
            "predictor_inputs": {
                "revel": row.get("mv_revel_score_full"),
                "am": row.get("mv_am_score_full"),
                "cadd": row.get("mv_cadd_phred_full"),
                "esm1b": row.get("mv_esm1b_score"),
                "eve": row.get("mv_eve_score"),
                "phylop": row.get("mv_phylop_score"),
                "maf": row.get("final_maf"),
            },
        }
    except Exception as e:
        return {"protein_change": pc, "error": f"{type(e).__name__}: {str(e)[:200]}"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--all", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=str, default="biochem_kcnq4")
    args = p.parse_args()

    df, seq = load_data()
    print(f"Loaded {len(df)} variants, KCNQ4 seq length={len(seq)}", flush=True)

    if args.all:
        sample = df.copy()
        tag = "all"
    else:
        sample = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)
        tag = f"n{args.n}_s{args.seed}"

    out_path = OUT_DIR / f"{args.out}_{tag}.jsonl"
    print(f"Output: {out_path}", flush=True)

    done = already_done(out_path)
    todo = sample[~sample.protein_change.isin(done)].reset_index(drop=True)
    print(f"Resume: {len(done)} done, {len(todo)} todo", flush=True)
    if len(todo) == 0:
        print("Nothing to do.", flush=True)
        return

    llm = LLMClient()
    out_handle = open(out_path, "a")
    write_lock = threading.Lock()
    rows = [r.to_dict() for _, r in todo.iterrows()]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_one, r, seq, llm): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception as e:
                src = futs[fut]
                res = {"protein_change": src.get("protein_change"),
                       "error": f"FUT_ERR {type(e).__name__}: {e}"}
            with write_lock:
                out_handle.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                out_handle.flush()
            if i % 50 == 0 or i == len(rows):
                el = (time.time() - t0) / 60
                rate = i / max(el, 0.01)
                eta = (len(rows) - i) / max(rate, 0.001)
                print(f"  {i}/{len(rows)}  elapsed {el:.1f}min  ETA {eta:.1f}min", flush=True)
    out_handle.close()

    # Spearman
    results = []
    with open(out_path) as f:
        for line in f:
            try:
                results.append(json.loads(line))
            except Exception:
                pass
    pairs = [(r["mave_score"], r["p_pathogenic"]) for r in results
             if r.get("mave_score") is not None and isinstance(r.get("p_pathogenic"), (int, float))]
    print(f"\nValid pairs: {len(pairs)}/{len(results)}")
    if len(pairs) >= 10:
        from scipy.stats import spearmanr
        m = [x[0] for x in pairs]; p_ = [x[1] for x in pairs]
        rho, pv = spearmanr(m, p_)
        print(f"Spearman ρ(p_path, mave) = {rho:.3f}  p={pv:.3e}  n={len(pairs)}")
        print("(Expect NEGATIVE — higher p_pathogenic ↔ lower mave functional score)")

        # Compare with single predictors
        print("\n--- Single-predictor baselines (Spearman vs mave) ---")
        df_r = pd.DataFrame(results)
        df_r["pred_revel"] = df_r["predictor_inputs"].apply(lambda d: d.get("revel") if isinstance(d, dict) else None)
        df_r["pred_am"]    = df_r["predictor_inputs"].apply(lambda d: d.get("am") if isinstance(d, dict) else None)
        df_r["pred_cadd"]  = df_r["predictor_inputs"].apply(lambda d: d.get("cadd") if isinstance(d, dict) else None)
        df_r["pred_esm1b"] = df_r["predictor_inputs"].apply(lambda d: d.get("esm1b") if isinstance(d, dict) else None)
        df_r["pred_eve"]   = df_r["predictor_inputs"].apply(lambda d: d.get("eve") if isinstance(d, dict) else None)
        for col in ["pred_revel", "pred_am", "pred_cadd", "pred_esm1b", "pred_eve"]:
            sub = df_r.dropna(subset=["mave_score", col])
            if len(sub) >= 10:
                rho2, _ = spearmanr(sub["mave_score"], sub[col])
                # ESM1b LLR: more negative = more disruptive, expect POSITIVE ρ with MAVE
                print(f"  {col:<14} ρ={rho2:+.3f}  n={len(sub)}")


if __name__ == "__main__":
    main()
