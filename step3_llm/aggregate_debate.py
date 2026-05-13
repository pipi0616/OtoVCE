"""step3_llm/aggregate_debate.py — Consolidate per-batch debate outputs.

Reads JSONL files in analysis/debate/outputs/ matching debate_v2_<split>_*.jsonl
(or a manually-supplied list) plus optional v2.1 repair patches, normalizes
classification strings, and writes:
  step3_llm/outputs/debate_<split>.csv          (paper-grade summary table)
  step3_llm/outputs/debate_<split>_full.jsonl   (full nested traces)

Also prints head-to-head metrics vs Tavtigian (step2 baseline) and InterVar
(if intervar_baseline_<split>.parquet is present in data/cache/).

Usage:
  python step3_llm/aggregate_debate.py val_temporal_extended
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEBATE_DIR = ROOT / "analysis" / "debate" / "outputs"
OUT_DIR = ROOT / "step3_llm" / "outputs"


def strict_norm(c: str | None) -> str | None:
    if not isinstance(c, str):
        return None
    cl = c.strip().lower()
    if cl in ("lp", "likely pathogenic"):
        return "Likely pathogenic"
    if cl in ("lb", "likely benign"):
        return "Likely benign"
    if cl == "pathogenic":
        return "Pathogenic"
    if cl == "benign":
        return "Benign"
    return "VUS"  # also catches VUS-leaning-* and unknown


def to_bin(c):
    if c in ("Pathogenic", "Likely pathogenic"):
        return 1
    if c in ("Benign", "Likely benign"):
        return 0
    return None


def aggregate(split: str) -> pd.DataFrame:
    # Load v2 batches for this specific split.
    # Naming convention:
    #   val_temporal_extended → debate_v2_00.jsonl … debate_v2_15.jsonl + debate_v2_remainder.jsonl
    #   any other split       → debate_v2_<split-keyword>_00.jsonl …
    if split == "val_temporal_extended":
        base = sorted(glob.glob(str(DEBATE_DIR / "debate_v2_[0-9][0-9].jsonl")))
        rem = DEBATE_DIR / "debate_v2_remainder.jsonl"
        if rem.exists():
            base.append(str(rem))
    else:
        # Use a slug derived from split (e.g., val_holdgene_otof → otof)
        slug = split.split("_")[-1]
        base = sorted(glob.glob(str(DEBATE_DIR / f"debate_v2_{slug}_*.jsonl")))
    base = [b for b in base if "summary" not in b and "demo" not in b]
    print(f"[aggregate] {split}: {len(base)} batch files")
    recs = []
    for f in base:
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
    if not recs:
        raise RuntimeError(f"No v2 batch outputs found in {DEBATE_DIR}")

    # Apply v2.1 repair patches (overrides matching variants).
    # Only relevant for val_temporal_extended (where the 7 LP→LB errors lived).
    repair_keys = {}
    if split == "val_temporal_extended":
        repair_path = DEBATE_DIR / "debate_v21_repair.jsonl"
        if repair_path.exists():
            for line in open(repair_path):
                r = json.loads(line.strip())
                repair_keys[(r["gene"], r["protein_change"])] = r
            print(f"  v2.1 repair patches: {len(repair_keys)}")

    final = []
    for r in recs:
        key = (r["gene"], r["protein_change"])
        final.append(repair_keys.get(key, r))

    # Build flat CSV
    rows = []
    for r in final:
        j = r.get("judge", {}) or {}
        p1 = r.get("prosecutor_r1", r.get("prosecutor", {})) or {}
        d1 = r.get("defender_r1", r.get("defender", {})) or {}
        raw = j.get("classification", "VUS")
        is_repaired = (r["gene"], r["protein_change"]) in repair_keys
        rows.append({
            "gene": r["gene"],
            "protein_change": r["protein_change"],
            "aa_pos": r["aa_pos"],
            "y": r.get("y_label"),
            "cls_step2": r.get("step2_class"),
            "net_pts_step2": r.get("step2_net_pts"),
            "cls_with_debate": strict_norm(raw),
            "cls_with_debate_raw": raw,
            "judge_confidence": j.get("confidence"),
            "judge_rationale": j.get("rationale", ""),
            "judge_dissent_log": " | ".join(j.get("dissent_log", []) or []),
            "judge_decisive_evidence": " | ".join(j.get("key_decisive_evidence", []) or []),
            "prosecutor_r1_class": p1.get("classification"),
            "prosecutor_r1_argument": p1.get("argument", ""),
            "defender_r1_class": d1.get("classification"),
            "defender_r1_argument": d1.get("argument", ""),
            "prosecutor_r2_rebuttal": r.get("prosecutor_r2_rebuttal", ""),
            "defender_r2_rebuttal": r.get("defender_r2_rebuttal", ""),
            "changed_by_debate": strict_norm(raw) != r.get("step2_class"),
            "_evaluator": "multi_agent_debate_v2.1" if is_repaired else "multi_agent_debate_v2",
        })

    df = pd.DataFrame(rows)

    # Write outputs
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"debate_{split}.csv"
    jsonl_path = OUT_DIR / f"debate_{split}_full.jsonl"
    df.to_csv(csv_path, index=False)
    with open(jsonl_path, "w") as f:
        for r in final:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {csv_path}")
    print(f"wrote {jsonl_path}")
    return df


def report(df: pd.DataFrame, split: str) -> None:
    df["bin"] = df.cls_with_debate.apply(to_bin)
    n = len(df)
    rescued = df.bin.notna().sum()
    correct = (df.bin == df.y).sum()
    sub = df[df.bin.notna()]
    y1 = df[df.y == 1]
    y0 = df[df.y == 0]
    wrong = int((y1.bin == 0).sum() + (y0.bin == 1).sum())

    print(f"\n=== Debate result on {n} VUS ({split}) ===")
    print(f"Class dist: {df.cls_with_debate.value_counts().to_dict()}")
    print(f"Rescue rate:    {rescued}/{n} = {100*rescued/n:.1f}%")
    if rescued:
        print(f"Precision:      {(sub.bin==sub.y).sum()}/{rescued} = {100*(sub.bin==sub.y).mean():.1f}%")
    print(f"Full-set acc:   {correct}/{n} = {100*correct/n:.1f}%")
    print(f"P/LP recovery:  {int((y1.bin==1).sum())}/{len(y1)} = {100*(y1.bin==1).mean():.0f}%")
    print(f"B/LB recovery:  {int((y0.bin==0).sum())}/{len(y0)} = {100*(y0.bin==0).mean():.0f}%")
    print(f"Wrong direction: {wrong}")

    # InterVar comparison
    iv_path = ROOT / "data" / "cache" / f"intervar_baseline_{split}.parquet"
    if iv_path.exists():
        iv = pd.read_parquet(iv_path)
        iv = iv[iv.queried_ok][["gene", "protein_change", "intervar_class"]]
        m = df.merge(iv, on=["gene", "protein_change"], how="left")

        def iv_bin(c):
            if c in ("Pathogenic", "Likely pathogenic"):
                return 1
            if c in ("Benign", "Likely benign"):
                return 0
            return None
        m["iv_bin"] = m.intervar_class.apply(iv_bin)
        n_iv = m.iv_bin.notna().sum()
        n_iv_correct = (m.iv_bin == m.y).sum()
        n_iv_wrong = ((m.iv_bin.notna()) & (m.iv_bin != m.y)).sum()
        print(f"\n=== InterVar baseline ===")
        print(f"Rescue rate:  {n_iv}/{n} = {100*n_iv/n:.1f}%")
        if n_iv:
            print(f"Precision:    {n_iv_correct}/{n_iv} = {100*n_iv_correct/n_iv:.1f}%")
        print(f"Wrong dir:    {int(n_iv_wrong)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", help="e.g. val_temporal_extended")
    args = p.parse_args()
    df = aggregate(args.split)
    report(df, args.split)
