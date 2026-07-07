"""Experiment 45 — Execution time and API cost per interpreted variant
(Reviewer 4, C3).

Measures, on a sample of VUS variants that reach the LLM evidence layer:
  - wall-clock time for literature retrieval (5 sources)
  - wall-clock time for the single Brnich LLM call (production default;
    ensemble is off by default per evidence_combiner.get_ps3_bs3_ps4_evidence)
  - DeepSeek token usage (prompt / completion / cached) captured from the API
  - API cost per variant at the DeepSeek list price

Only VUS-at-rule-engine variants incur this cost; variants the rule engine
classifies confidently bypass the LLM layer entirely (side-branch in Methods).

Outputs: results/45_cost_timing.csv / .md
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "step5_experiments/results"

from src.agent.llm_client import LLMClient, DEFAULT_MODEL
from src.agent.brnich import build_user_prompt, BRNICH_SYSTEM
from src.agent.literature_retriever import retrieve_literature
from openai import OpenAI

N_SAMPLE = 40
SEED = 42

# DeepSeek-chat (V3) list price, USD per 1M tokens. Verify/annotate at write-up.
PRICE_IN_CACHE_MISS = 0.27
PRICE_IN_CACHE_HIT  = 0.07
PRICE_OUT           = 1.10


def measure_one(client: OpenAI, gene, variant):
    t0 = time.perf_counter()
    lit = retrieve_literature(gene=gene, protein_change=variant,
                              disease_context="hearing loss", maxdate="2023/12/31")
    t_ret = time.perf_counter() - t0

    prompt = build_user_prompt(gene, variant, lit, mech_probs=None)
    system = BRNICH_SYSTEM + "\n\nRespond ONLY with valid JSON. No markdown, no prose."
    t1 = time.perf_counter()
    resp = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        temperature=0.1, max_tokens=700,
        response_format={"type": "json_object"},
    )
    t_llm = time.perf_counter() - t1
    u = resp.usage
    cache_hit = getattr(u, "prompt_cache_hit_tokens", 0) or 0
    cache_miss = getattr(u, "prompt_cache_miss_tokens", None)
    if cache_miss is None:
        cache_miss = u.prompt_tokens - cache_hit
    return {
        "gene": gene, "protein_change": variant, "n_lit": len(lit),
        "t_retrieval_s": t_ret, "t_llm_s": t_llm, "t_total_s": t_ret + t_llm,
        "tok_in": u.prompt_tokens, "tok_out": u.completion_tokens,
        "tok_cache_hit": cache_hit, "tok_cache_miss": cache_miss,
    }


def main():
    # sample VUS variants from the temporal cohort that reached the LLM layer
    agg = pd.read_csv(ROOT / "step3_llm/outputs/aggregated_val_temporal_extended.csv",
                      low_memory=False)
    vus = agg[agg.preliminary_class.eq("VUS")].drop_duplicates(["gene", "protein_change"])
    sample = vus.sample(min(N_SAMPLE, len(vus)), random_state=SEED)
    print(f"Measuring {len(sample)} VUS variants (retrieval + 1 LLM call each)")

    base = LLMClient()  # validates API key / loads .env
    client = base.client
    rows = []
    for i, (_, r) in enumerate(sample.iterrows(), 1):
        try:
            rec = measure_one(client, r.gene, r.protein_change)
            rows.append(rec)
        except Exception as e:
            print(f"  [{i}] {r.gene} {r.protein_change} ERROR {type(e).__name__}: {e}")
        if i % 10 == 0:
            print(f"  {i}/{len(sample)}")

    df = pd.DataFrame(rows)
    df["cost_usd"] = (df.tok_cache_hit * PRICE_IN_CACHE_HIT
                      + df.tok_cache_miss * PRICE_IN_CACHE_MISS
                      + df.tok_out * PRICE_OUT) / 1e6
    df.to_csv(RES / "45_cost_timing.csv", index=False)

    def ms(x): return f"{x.mean():.1f} ± {x.std():.1f}"
    md = [
        "# Execution time and API cost per interpreted variant (Exp 45)",
        "",
        f"N = {len(df)} VUS variants routed to the LLM evidence layer. "
        f"Model: {DEFAULT_MODEL}. Single Brnich call (production default).",
        "",
        "| Quantity | Mean | Median |",
        "|---|--:|--:|",
        f"| Literature retrieval (5 sources), s | {df.t_retrieval_s.mean():.1f} | {df.t_retrieval_s.median():.1f} |",
        f"| LLM Brnich call, s | {df.t_llm_s.mean():.1f} | {df.t_llm_s.median():.1f} |",
        f"| **Total wall-clock per variant, s** | **{df.t_total_s.mean():.1f}** | **{df.t_total_s.median():.1f}** |",
        f"| Prompt tokens | {df.tok_in.mean():.0f} | {df.tok_in.median():.0f} |",
        f"| Completion tokens | {df.tok_out.mean():.0f} | {df.tok_out.median():.0f} |",
        f"| **API cost per variant, USD** | **${df.cost_usd.mean():.4f}** | **${df.cost_usd.median():.4f}** |",
        "",
        f"At the DeepSeek list price (cache-miss ${PRICE_IN_CACHE_MISS}/M input, "
        f"cache-hit ${PRICE_IN_CACHE_HIT}/M, ${PRICE_OUT}/M output), the mean "
        f"cost is **${df.cost_usd.mean():.4f} per interpreted variant** "
        f"(≈ ${df.cost_usd.mean()*1000:.2f} per 1,000 variants). Only variants "
        "left uncertain by the rule engine incur this cost; confidently "
        "classified variants bypass the LLM layer.",
    ]
    (RES / "45_cost_timing.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
