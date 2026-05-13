"""step3_llm/build_debate_inputs.py — Prepare multi-agent debate batches.

Reads step1 enriched + step2 fired-rules CSVs, extracts the VUS subset,
formats per-variant evidence text, splits into N batches, and writes:
  analysis/debate/inputs/all_<split>_vus.jsonl
  analysis/debate/inputs/batch_<split>_NN.jsonl  (one per batch)

Usage:
  python step3_llm/build_debate_inputs.py val_temporal_extended --n-batches 16
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from step3_llm.agent.debate import format_evidence


def build_inputs(split: str, n_batches: int = 16) -> int:
    step2_csv = ROOT / "step2_rules" / "outputs" / f"rules_fired_{split}.csv"
    step1_csv = ROOT / "step1_enrich" / "outputs" / f"enriched_{split}.csv"
    if not step2_csv.exists():
        raise FileNotFoundError(f"step2 missing: {step2_csv}")
    if not step1_csv.exists():
        raise FileNotFoundError(f"step1 missing: {step1_csv}")

    step2 = pd.read_csv(step2_csv)
    step1 = pd.read_csv(step1_csv)
    keep1 = ["gene", "protein_change", "final_revel", "final_cadd",
             "final_am_score", "plm_pred_pb", "mv_eve_score",
             "mv_esm1b_score", "mv_phylop_score", "final_maf",
             "mv_gnomad_hom_total"]
    df = step2.merge(step1[[c for c in keep1 if c in step1.columns]],
                      on=["gene", "protein_change"], how="left")
    vus = df[df.preliminary_class == "VUS"].copy().reset_index(drop=True)
    print(f"[{split}] step2 VUS to debate: {len(vus)}")

    out_dir = ROOT / "analysis" / "debate" / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for _, r in vus.iterrows():
        rec = r.to_dict()
        records.append({
            "id": f"{rec['gene']}_{rec['protein_change']}",
            "gene": rec["gene"],
            "protein_change": rec["protein_change"],
            "aa_pos": int(rec["aa_pos"]) if pd.notna(rec["aa_pos"]) else None,
            "y_label": int(rec["y"]) if pd.notna(rec.get("y")) else None,
            "step2_class": rec["preliminary_class"],
            "step2_net_pts": int(rec["net_pts"]),
            "evidence_text": format_evidence(rec),
        })

    full_path = out_dir / f"all_{split}_vus.jsonl"
    with open(full_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"  wrote {full_path}")

    size = math.ceil(len(records) / n_batches)
    n_written = 0
    for i in range(n_batches):
        chunk = records[i*size:(i+1)*size]
        if not chunk:
            continue
        bp = out_dir / f"batch_{split}_{i:02d}.jsonl"
        with open(bp, "w") as f:
            for r in chunk:
                f.write(json.dumps(r) + "\n")
        print(f"  batch_{split}_{i:02d}: {len(chunk)} variants")
        n_written += 1
    return n_written


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", help="e.g. val_temporal_extended")
    p.add_argument("--n-batches", type=int, default=16)
    args = p.parse_args()
    build_inputs(args.split, args.n_batches)
