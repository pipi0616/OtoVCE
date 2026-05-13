"""LLM-only baseline ablation.

For each variant, ask DeepSeek-V3 directly:
  "Given variant X in gene G associated with hearing loss, classify
   as Pathogenic / Likely pathogenic / VUS / Likely benign / Benign."

NO retrieval, NO rule engine, NO ACMG framework, NO temperature filter.
This is the "what if we just wrap GPT" ablation that ML reviewers
demand. Expected: high FP rate (LLM tends to call uncertain variants
"likely pathogenic" based on name patterns / training memory of HL
genes), AUC well below our structured pipeline's 0.967, recall on
y=1 VUS may look superficially OK but precision will collapse.

The point of this baseline is to demonstrate that our rule engine +
literature retrieval + structured Brnich prompting are not
ornamental — removing them makes the system unsafe.

Usage:
  python -m src.scoring.llm_only_baseline val_temporal_extended 1885
"""
from __future__ import annotations
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent.llm_client import LLMClient

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")
CHECKPOINT_EVERY = 100
N_WORKERS = int(os.environ.get("N_WORKERS", "8"))


SYSTEM_PROMPT = """You are an expert clinical molecular geneticist.
Given a variant in a gene associated with hearing loss, you classify
the variant as one of: Pathogenic, Likely pathogenic, VUS, Likely benign, Benign.

Output valid JSON only:
{"classification": "Pathogenic"|"Likely pathogenic"|"VUS"|"Likely benign"|"Benign",
 "confidence": "high"|"medium"|"low",
 "reasoning": "<2-3 sentence explanation>"}
"""


def _user_prompt(gene: str, protein_change: str) -> str:
    return (
        f"Variant: {gene} p.{protein_change}\n"
        f"Disease context: hearing loss\n\n"
        f"Classify this variant per ACMG/AMP nomenclature."
    )


def _process_one(payload, llm: LLMClient) -> dict:
    idx, row = payload
    t0 = time.time()
    try:
        out = llm.call_json(
            system=SYSTEM_PROMPT,
            user=_user_prompt(row.gene, row.protein_change),
            temperature=0.1, max_tokens=300,
        )
        cls = out.get("classification", "VUS")
        conf = out.get("confidence", "low")
        reasoning = (out.get("reasoning") or "")[:300]
        if "error" in out:
            cls, conf, reasoning = "ERROR", "n/a", out.get("error", "")[:200]
    except Exception as e:
        cls, conf, reasoning = "ERROR", "n/a", str(e)[:200]
    return {
        "gene": row.gene,
        "protein_change": row.protein_change,
        "y": int(row.y),
        "llm_only_class": cls,
        "llm_only_confidence": conf,
        "llm_only_reasoning": reasoning,
        "_t_s": round(time.time() - t0, 2),
    }


def main(split: str = "val_temporal_extended", n_variants: int = 1885):
    if split == "val_temporal_extended":
        clean_path = CACHE / f"enriched_{split}_temporal_clean.parquet"
        df_all = pd.read_parquet(clean_path) if clean_path.exists() else \
                 pd.read_parquet(CACHE / f"enriched_{split}.parquet")
    else:
        df_all = pd.read_parquet(CACHE / f"enriched_{split}.parquet")

    # Same sample as run_agent_full so direct comparison is per-variant aligned.
    if len(df_all) > n_variants:
        sample = df_all.sample(n=n_variants, random_state=42).reset_index(drop=True)
    else:
        sample = df_all.copy()
    print(f"LLM-only baseline on {len(sample)} variants from {split} "
          f"(y=1 {(sample.y==1).sum()}, y=0 {(sample.y==0).sum()})", flush=True)

    out_path = CACHE / f"llm_only_baseline_{split}_{n_variants}.parquet"
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        done = set(zip(existing.gene, existing.protein_change))
        print(f"Resume: {len(done)} already done", flush=True)
    else:
        existing = pd.DataFrame()
        done = set()

    todo = sample[~sample.apply(
        lambda r: (r.gene, r.protein_change) in done, axis=1)]
    if len(todo) == 0:
        print("Nothing to do.")
        return

    llm = LLMClient()
    new_rows: list[dict] = []
    lock = threading.Lock()
    t_start = time.time()
    total_done = len(done)

    print(f"Dispatching {len(todo)} across {N_WORKERS} workers...", flush=True)
    payloads = list(enumerate(todo.itertuples(index=False)))
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(_process_one, p, llm): p for p in payloads}
        completed = 0
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                new_rows.append(rec)
                total_done += 1
                completed += 1
                elapsed = time.time() - t_start
                rate = completed / max(elapsed, 1)
                eta = (len(todo) - completed) / max(rate, 0.001) / 60
                print(f"[{total_done}/{len(sample)}] {rec['gene']:<10} "
                      f"{rec['protein_change']:<15} y={rec['y']} → "
                      f"{rec['llm_only_class']:<20} ({rec.pop('_t_s', 0)}s, ETA {eta:.1f}min)",
                      flush=True)
                if len(new_rows) >= CHECKPOINT_EVERY:
                    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
                    combined.to_parquet(out_path, index=False)
                    existing = combined
                    new_rows = []
                    print(f"  [CHECKPOINT] saved {len(combined)} rows", flush=True)

    if new_rows:
        combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
        combined.to_parquet(out_path, index=False)
        existing = combined

    t_total = (time.time() - t_start) / 60
    print(f"\n══ DONE ══\nWall time: {t_total:.1f} min\nOutput: {out_path}")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val_temporal_extended"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1885
    main(split, n)
