"""step2_rules/rules.py — Apply 17 deterministic ACMG rules → human-readable CSV.

For each variant in step1's enriched CSV, run every deterministic rule
(no LLM), record per-rule fire status + strength + evidence text, plus
Tavtigian net points and a preliminary classification.

The output CSV is designed to be opened directly in Excel/Numbers and
to make the rule engine's reasoning fully visible — no black box.

INPUT:
  step1_enrich/outputs/enriched_<split>.csv
    (symlinked at step2_rules/inputs/from_step1/)

OUTPUT:
  step2_rules/outputs/rules_fired_<split>.csv
    Columns: identity + (rule_fired, rule_strength, rule_evidence) × 17 rules
             + net_pts + preliminary_class

USAGE (from project root):
  python step2_rules/rules.py                      # all REGISTERED_SPLITS
  python step2_rules/rules.py val_holdgene_otof    # one or more splits
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rules.context import variant_from_row  # noqa: E402
from src.rules.gene_inheritance import inheritance_of  # noqa: E402
from src.rules.hl_vcep_engine import run_rules, tavtigian_score  # noqa: E402


# Tavtigian 2018 Bayesian formulation: P_post = sigmoid(logit(prior) + net_pts * ln(350)/8).
# prior 0.10 = ClinGen SVI default; 350× odds-ratio per Very-Strong = 8 points.
_TAV_LOG_PRIOR_ODDS = math.log(0.10 / 0.90)
_TAV_LOG_OR_PER_PT = math.log(350) / 8


def tavtigian_posterior(net_pts: int, prior: float = 0.10) -> float:
    log_odds = math.log(prior / (1 - prior)) + _TAV_LOG_OR_PER_PT * net_pts
    return 1.0 / (1.0 + math.exp(-log_odds))

INPUT_DIR = Path(__file__).resolve().parent / "inputs" / "from_step1"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Display order: pathogenic (very strong → supporting) → benign (stand-alone → supporting)
RULE_DISPLAY_ORDER = [
    # Pathogenic
    "PVS1",
    "PS1",
    "PM1", "PM2_Supporting", "PM4", "PM5",
    "PP2", "PP3",
    # HL-specific extensions (pathogenic-direction)
    "PP4_HL_mech", "PP_PLM_supporting",
    # Benign
    "BA1",
    "BS1", "BS2",
    "BP1", "BP4", "BP7",
    # HL-specific extension (benign-direction)
    "BP4_HL_mech",
]

REGISTERED_SPLITS = [
    "val_temporal_extended",
    "val_holdgene_otof",
    "val_dvd_strong",
    "vus_pool",
]


def process_split(split: str) -> Path | None:
    csv_in = INPUT_DIR / f"enriched_{split}.csv"
    if not csv_in.exists():
        print(f"  [{split}] ⏭  skip — no CSV from step1: {csv_in.name}")
        return None

    df = pd.read_csv(csv_in)
    print(f"  [{split}] reading {csv_in.name}: {len(df)} variants")

    rows = []
    fire_counts: dict[str, int] = {r: 0 for r in RULE_DISPLAY_ORDER}

    for _, row in df.iterrows():
        v = variant_from_row(row)
        results = run_rules(v, with_agent=False)
        score = tavtigian_score(results)

        out = {
            "gene": v.gene,
            "protein_change": v.protein_change,
            "aa_pos": v.aa_pos,
            "y": row.get("y", None),
            "consequence": v.consequence,
            "inheritance": inheritance_of(v.gene),
        }
        for rule_name in RULE_DISPLAY_ORDER:
            r = results.get(rule_name)
            if r is None:
                out[f"{rule_name}_fired"] = False
                out[f"{rule_name}_strength"] = "none"
                out[f"{rule_name}_evidence"] = "(rule not registered)"
            else:
                out[f"{rule_name}_fired"] = r.triggered
                out[f"{rule_name}_strength"] = r.strength
                out[f"{rule_name}_evidence"] = r.evidence
                if r.triggered:
                    fire_counts[rule_name] += 1
        out["net_pts"] = score["net_pts"]
        out["p_post_step2"] = tavtigian_posterior(score["net_pts"])
        out["preliminary_class"] = score["classification"]
        rows.append(out)

    df_out = pd.DataFrame(rows)
    csv_out = OUTPUT_DIR / f"rules_fired_{split}.csv"
    df_out.to_csv(csv_out, index=False)

    # Summary log
    n = len(df_out)
    print(f"  [{split}] ✓ wrote {csv_out.relative_to(ROOT)} "
          f"({n} rows × {len(df_out.columns)} cols)")
    print(f"    classification dist: "
          f"{dict(df_out['preliminary_class'].value_counts())}")
    print(f"    rule fire counts (out of {n}):")
    for rule_name in RULE_DISPLAY_ORDER:
        c = fire_counts[rule_name]
        if c > 0:
            print(f"      {rule_name:22s} {c:>4d} ({100*c/n:>5.1f}%)")
    return csv_out


def main() -> None:
    if len(sys.argv) > 1:
        splits = sys.argv[1:]
    else:
        splits = REGISTERED_SPLITS
    print(f"step2_rules — applying ACMG rules to {len(splits)} split(s)")
    for s in splits:
        process_split(s)


if __name__ == "__main__":
    main()
