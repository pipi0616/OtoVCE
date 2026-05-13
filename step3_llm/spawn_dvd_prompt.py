"""step3_llm/spawn_dvd_prompt.py — Generate v3-open prompts for DVD.

For val_dvd_strong (non-blind dataset where LLM training cutoff post-dates
most DVD entries), we use the v3-open variant: no zero-citation restriction.
Print one prompt per batch (to stdout) so you can paste into Agent tool calls.

Usage:
  python step3_llm/spawn_dvd_prompt.py 0   # prints prompt for batch_00
  python step3_llm/spawn_dvd_prompt.py 0 16  # prints prompts for batches 0-15
"""
from __future__ import annotations

import argparse
import sys


PROMPT_TEMPLATE = """Run multi-agent ACMG debate (v3-OPEN, no leakage restriction) on hearing-loss VUS from val_dvd_strong (DVD high-confidence subset).

INPUT: /Users/pipi/Projects/QAFI_Paper/hearing_agent/analysis/debate/inputs/batch_val_dvd_strong_{nn:02d}.jsonl (~26 variants)
OUTPUT: /Users/pipi/Projects/QAFI_Paper/hearing_agent/analysis/debate/outputs/debate_v3open_strong_{nn:02d}.jsonl

NON-BLIND DATASET — IMPORTANT CONTEXT:
- val_dvd_strong is NOT time-split. Most DVD entries pre-date your training cutoff.
- You MAY freely use prior knowledge of ClinVar / DVD / HGMD / gnomAD when reasoning.
- This is realistic clinical deployment, not a blind benchmark.
- y_label is hidden ground truth — copy through but never use in reasoning.
- Citation discipline relaxed: cite by descriptive phrase ("documented in ClinVar with multiple submitters as Likely pathogenic"). Do NOT fabricate specific PMIDs / DOIs / author names that don't exist. If unsure, omit.

PER VARIANT — TWO debate rounds + judge:

ROUND 1:
PROSECUTOR_R1: argue P/LP with MOLECULAR MECHANISM narrative + DISEASE CONTEXT + (optionally) prior knowledge of variant's database status. 4-6 sentences. {{classification, confidence, argument, key_evidence}}.

DEFENDER_R1: argue B/LB OR VUS with mechanism critique + (optionally) prior knowledge. 4-6 sentences. {{classification, confidence, argument, key_evidence}}.

ROUND 2 — short rebuttals (2-3 sentences each):
PROSECUTOR_R2_REBUTTAL responds to defender_R1.
DEFENDER_R2_REBUTTAL responds to prosecutor_R1.

JUDGE: VCEP-style verdict 4-7 sentences in senior VCEP curator voice. May explicitly note "based on training knowledge of ClinVar" when relevant. {{classification, confidence, rationale, dissent_log, key_decisive_evidence}}.

DISCIPLINE RULES (still applied):
1. LB only if fired benign rule (BA1/BS1/BS2/BP4) OR AF >= 5e-5.
2. Conservative substitution alone cannot override pathogenic-direction rules.
3. Predictor-consensus benign without fired BP4 = BP4_supporting at most, not LB.
4. Honest VUS acceptable when truly insufficient.
5. LP only if PM2_Supporting + at least one of (PM5, PVS1, PP4_HL_mech) formally fires.

Use ONLY: "Pathogenic"|"Likely pathogenic"|"VUS"|"Likely benign"|"Benign". No abbreviations / leaning suffixes.

Output JSON line per variant: {{id, gene, protein_change, aa_pos, step2_class:"VUS", step2_net_pts, y_label copied, prosecutor_r1, defender_r1, prosecutor_r2_rebuttal, defender_r2_rebuttal, judge}}.

Sequential processing, write-and-forget via python3 -c json.dumps for safe Bash append.

WHEN DONE: <150 word summary: N processed, judge classification distribution (5 standard strings only), self-audit for fabricated PMIDs."""


def make_prompt(nn: int) -> str:
    return PROMPT_TEMPLATE.format(nn=nn)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=int)
    p.add_argument("count", type=int, nargs="?", default=1)
    args = p.parse_args()
    for i in range(args.start, args.start + args.count):
        print(f"\n========== batch {i:02d} ==========\n")
        print(make_prompt(i))
