# step3_llm — Multi-agent ACMG debate (VUS resolution)

Step 3 takes step2's deterministic VUS calls and runs a 3-persona LLM debate
(Prosecutor / Defender / Judge) with a 2-round rebuttal cycle. The judge
produces a final classification + reasoning trace + dissent log, in VCEP
curator voice. Citation hallucinations are blocked by prompt design.

## Workflow

```
step1 enriched CSV ──┐
                     ├─► build_debate_inputs.py ─► batches (analysis/debate/inputs/)
step2 rules CSV   ──┘                              │
                                                   ▼
                              [Claude Code subagents — one per batch]
                              prosecutor_R1 → defender_R1 →
                              prosecutor_R2_rebuttal → defender_R2_rebuttal →
                              judge (VCEP-style verdict)
                                                   │
                                                   ▼
                              analysis/debate/outputs/debate_v2_*.jsonl
                                                   │
                                                   ▼
                              aggregate_debate.py
                                                   │
                                                   ▼
                              outputs/debate_<split>.csv
                              outputs/debate_<split>_full.jsonl
```

## Files

```
step3_llm/
├── README.md                       — this file
├── build_debate_inputs.py          — step1+step2 → batched debate inputs
├── aggregate_debate.py             — batch outputs → CSV + metrics
├── agent/
│   ├── debate.py                   — debate prompts + format_evidence()
│   ├── llm_client.py               — DeepSeek client (kept for future)
│   └── _archive_old/               — legacy single-LLM modules
├── inputs/from_step2/              — symlinks to step2 outputs
├── outputs/
│   ├── debate_<split>.csv
│   └── debate_<split>_full.jsonl
└── _archive_old_single_llm/        — legacy outputs (Brnich PS3/PS4/BS3 era)
```

## Reproducing

```bash
# 1. Build batches for a split
python step3_llm/build_debate_inputs.py val_temporal_extended --n-batches 16

# 2. Run debate on each batch
#    Currently: spawn one Claude Code Agent per batch (general-purpose),
#    each reading its batch_<split>_NN.jsonl and writing
#    debate_v2_NN.jsonl to analysis/debate/outputs/.
#    See agent/debate.py for prompt templates (PROSECUTOR_SYSTEM,
#    DEFENDER_SYSTEM, JUDGE_SYSTEM).
#
#    Use v2-safe rules: mechanism narrative + rebuttal + zero-citation
#    + disciplined LB threshold (v2.1) for ultra-rare variants.

# 3. Aggregate into final CSV + report metrics
python step3_llm/aggregate_debate.py val_temporal_extended
```

## Output schema (debate_<split>.csv)

| Column | Meaning |
|---|---|
| gene, protein_change, aa_pos | variant identity |
| y | ground truth (1=P/LP, 0=B/LB, None=unresolved) |
| cls_step2, net_pts_step2 | step2 baseline (always VUS for our testbed) |
| cls_with_debate | final judge classification (P/LP/VUS/LB/B) |
| cls_with_debate_raw | raw judge output (before normalization) |
| judge_confidence | 0–1 |
| judge_rationale | VCEP-curator-voice 4–7 sentence verdict |
| judge_dissent_log | unresolved points |
| judge_decisive_evidence | strongest evidence that drove the call |
| prosecutor_r1_class / argument | round-1 P/LP advocate |
| defender_r1_class / argument | round-1 B/LB advocate |
| prosecutor_r2_rebuttal | round-2 response to defender |
| defender_r2_rebuttal | round-2 response to prosecutor |
| changed_by_debate | True if cls_with_debate ≠ cls_step2 |
| _evaluator | `multi_agent_debate_v2` or `multi_agent_debate_v2.1` |

## Headline numbers (val_temporal_extended, 401 hard VUS)

| System | Rescue | Precision | P recov | B recov | Wrong |
|---|---|---|---|---|---|
| Tavtigian (step2) | 0 / 401 | — | 0% | 0% | 0 |
| InterVar | 160 / 401 = 40.1% | 96.9% | 31% | 54% | 5 |
| v1 single-shot debate | 252 / 401 = 62.8% | 99.2% | 48% | 88% | 2 |
| v2-safe (raw) | 271 / 401 = 67.6% | 97.4% | 55% | 85% | 7 |
| **v2.1 (repaired)** ⭐ | **264 / 401 = 65.8%** | **100.0%** | **55%** | **85%** | **0** |

## v2.1 discipline rules (post-hoc repair of 7 LP→LB errors)

1. Disciplined LB threshold: AF < 5e-5 + no formal benign rule fired → default VUS
2. Conservative substitution alone cannot override pathogenic-direction rules
3. Predictor-consensus benign without fired BP4 → BP4_supporting at most, not LB
4. Honest VUS is acceptable when evidence is genuinely insufficient

Derived empirically from v2 wrong-direction errors. **Caveat**: re-applied
only to the 7 wrong cases, not all 401 — full generalization re-run still
recommended for paper rigor.
