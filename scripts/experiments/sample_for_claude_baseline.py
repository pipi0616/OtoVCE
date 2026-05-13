"""Sample 100 variants from val_temporal_extended (50 y=1, 50 y=0)
stratified, fixed seed, for the Claude-direct LLM-only baseline.

Outputs:
  /tmp/claude_baseline_input.json  — list of {gene, pc} only (no y, no
                                    predictors, no PMIDs) for the chat
  /tmp/claude_baseline_truth.parquet — the ground-truth y for scoring
"""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")

SEED = 42
N_PER_CLASS = 50


def main():
    df = pd.read_parquet(CACHE / "agent_run_val_temporal_extended_1885_llm_lit_v2_v3_pp3_active.parquet")
    y1 = df[df.y == 1].sample(n=N_PER_CLASS, random_state=SEED).reset_index(drop=True)
    y0 = df[df.y == 0].sample(n=N_PER_CLASS, random_state=SEED).reset_index(drop=True)
    sample = pd.concat([y1, y0], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Truth file (with y)
    truth = sample[["gene", "protein_change", "y"]].copy()
    truth.to_parquet("/tmp/claude_baseline_truth.parquet", index=False)

    # Input for chat (no y)
    input_rows = [{"id": i, "gene": r.gene, "pc": r.protein_change}
                  for i, r in sample.reset_index(drop=True).iterrows()]
    Path("/tmp/claude_baseline_input.json").write_text(json.dumps(input_rows, indent=2))
    print(f"Wrote {len(input_rows)} variants to /tmp/claude_baseline_input.json")
    print(f"Wrote ground truth to /tmp/claude_baseline_truth.parquet")
    # Print first few to confirm
    print("\nFirst 5 sampled:")
    for r in input_rows[:5]:
        print(f"  id={r['id']}: {r['gene']} p.{r['pc']}")
    print(f"\ny=1 count: {(truth.y==1).sum()}, y=0 count: {(truth.y==0).sum()}")


if __name__ == "__main__":
    main()
