"""step5_experiments/06_cofire_ablation.py — Cofire safeguard on/off.

Re-run step2_rules with BP4_HL_MECH_REQUIRE_COFIRE=0 (off) and =1 (on, default)
on each split, then re-aggregate step3 and compare:
  - With cofire ON (current default): some BP4_HL_mech-only benigns -> VUS
  - With cofire OFF: BP4_HL_mech standalone fires -> potentially more FN on AD/XL HL

OUTPUT:
  step5_experiments/results/06_cofire_ablation.csv / .md
"""
from __future__ import annotations

import os
import sys
import subprocess
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]


def run_with_cofire(value: str, label: str) -> dict[str, dict]:
    """Re-run step2 + step3 aggregator with given cofire env value. Returns per-split metrics."""
    print(f"\n--- Running with BP4_HL_MECH_REQUIRE_COFIRE={value} ({label}) ---")
    env = os.environ.copy()
    env["BP4_HL_MECH_REQUIRE_COFIRE"] = value
    env["PYTHONPATH"] = str(ROOT)

    # Step 2 re-run on all splits
    res = subprocess.run(["python3", "step2_rules/rules.py"] + SPLITS,
                         cwd=ROOT, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("step2 failed:", res.stderr[-500:])
        return {}

    # Step 3 re-import + aggregate (PS3_t1, PS3_t2 already in tier2 CSVs)
    subprocess.run(["python3", "step3_llm/tier1_lookup.py"] + SPLITS,
                   cwd=ROOT, env=env, capture_output=True, text=True)
    subprocess.run(["python3", "step3_llm/import_legacy_tier2.py"] + SPLITS,
                   cwd=ROOT, env=env, capture_output=True, text=True)
    subprocess.run(["python3", "step3_llm/dvd_pmid_rule.py", "val_dvd_strong"],
                   cwd=ROOT, env=env, capture_output=True, text=True)
    subprocess.run(["python3", "step3_llm/aggregate_step3.py"] + SPLITS,
                   cwd=ROOT, env=env, capture_output=True, text=True)

    # Collect metrics
    metrics = {}
    for s in SPLITS:
        df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{s}.csv")
        df = df[df.y.notna()]
        y = df.y.astype(int)
        cls = df.final_class
        is_p = cls.isin(["Pathogenic", "Likely pathogenic"])
        is_b = cls.isin(["Benign", "Likely benign"])
        TP = int(((y == 1) & is_p).sum())
        FP = int(((y == 0) & is_p).sum())
        FN = int(((y == 1) & is_b).sum())
        n1 = int((y == 1).sum())
        n0 = int((y == 0).sum())
        auc = roc_auc_score(y, df.p_post_step3)
        vus_y1 = int(((y == 1) & cls.eq("VUS")).sum())
        metrics[s] = {
            "AUC": auc,
            "Sens_pct": 100 * TP / max(1, n1),
            "FPR_pct": 100 * FP / max(1, n0),
            "FNR_pct": 100 * FN / max(1, n1),
            "VUS_y1": vus_y1,
            "TP": TP, "FP": FP, "FN": FN,
        }
    return metrics


def main():
    all_results = {}
    for value, label in [("0", "cofire OFF"), ("1", "cofire ON (default)")]:
        all_results[label] = run_with_cofire(value, label)

    rows = []
    for label, mset in all_results.items():
        for split, m in mset.items():
            rows.append({"config": label, "split": split, **m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "06_cofire_ablation.csv", index=False)
    print("\n=== Summary ===")
    print(df.to_string(index=False))

    # Markdown
    with open(OUT / "06_cofire_ablation.md", "w") as f:
        f.write("# Cofire safeguard ablation (BP4_HL_MECH_REQUIRE_COFIRE)\n\n")
        for split in SPLITS:
            f.write(f"## {split}\n\n")
            f.write("| Configuration | AUC | Sens% | FPR% | FNR% | VUS y=1 |\n")
            f.write("|---|:-:|:-:|:-:|:-:|:-:|\n")
            for label in ["cofire OFF", "cofire ON (default)"]:
                m = all_results[label].get(split)
                if m:
                    f.write(f"| {label} | {m['AUC']:.4f} | {m['Sens_pct']:.2f}% | "
                            f"{m['FPR_pct']:.2f}% | {m['FNR_pct']:.2f}% | {m['VUS_y1']} |\n")
            f.write("\n")
    print(f"\nWrote {OUT/'06_cofire_ablation.md'}")


if __name__ == "__main__":
    main()
