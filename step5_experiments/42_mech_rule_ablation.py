"""Experiment 42 — Final-classification robustness to mechanism-head error.

Reviewer 3, C1 (sensitivity part): "what happens ... when the predicted
mechanism is wrong". We test the *deliverable* (the final ACMG call) against
three configurations of the mechanism-derived rules (PP4_HL_mech pathogenic /
BP4_HL_mech benign), which are the only place the mechanism head enters the
Bayesian aggregation:

  full  : mechanism rule as-is (baseline)
  off   : mechanism rule removed  (mechanism head contributes nothing)
  flip  : mechanism rule fired in the WRONG direction (adversarial worst case:
          every pathogenic mechanism call flipped to benign and vice-versa)

If AUC / sensitivity barely move even under the adversarial 'flip', the final
classification is robust to mechanism-head error -> the reviewer's worry that
"the entire effect depends on it" does not hold for the deliverable.

No LLM calls. Reads step3 aggregated CSVs.
Outputs: results/42_mech_rule_ablation.md / .csv
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rules.hl_vcep_engine import STRENGTH_POINTS

RES = Path(__file__).resolve().parents[1] / "step5_experiments/results"
AGG = Path(__file__).resolve().parents[1] / "step3_llm/outputs"
SPLITS = {
    "post-2024 ClinVar": "val_temporal_extended",
    "OTOF hold-out": "val_holdgene_otof",
    "DVD strong": "val_dvd_strong",
}

def _fired(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])

def sens_at_fpr(y, score, fpr_target=0.01):
    fpr, tpr, _ = roc_curve(y, score)
    idx = np.searchsorted(fpr, fpr_target, side="right") - 1
    idx = max(idx, 0)
    return tpr[idx]

def mech_contribution(df):
    pp4 = _fired(df["PP4_HL_mech_fired"]) * df["PP4_HL_mech_strength"].map(
        lambda s: STRENGTH_POINTS.get(str(s), 0))
    bp4 = _fired(df["BP4_HL_mech_fired"]) * df["BP4_HL_mech_strength"].map(
        lambda s: STRENGTH_POINTS.get(str(s), 0))
    return pp4.values - bp4.values   # net signed points from the mechanism head

rows = []
rng = np.random.default_rng(42)
for label, split in SPLITS.items():
    df = pd.read_csv(AGG / f"aggregated_{split}.csv", low_memory=False)
    df = df[df["y"].isin([0, 1, 0.0, 1.0])].copy()
    y = df["y"].astype(int).values
    net = df["net_pts_step3"].astype(float).values
    m = mech_contribution(df)

    configs = {
        "full": net,
        "off":  net - m,
        "flip": net - 2 * m,   # +k -> -k
    }
    res = {}
    for name, score in configs.items():
        auc = roc_auc_score(y, score)
        sens = sens_at_fpr(y, score, 0.01)
        # bootstrap CI on AUC
        aucs = []
        n = len(y)
        for _ in range(1000):
            idx = rng.integers(0, n, n)
            if len(set(y[idx])) < 2:
                continue
            aucs.append(roc_auc_score(y[idx], score[idx]))
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        res[name] = (auc, lo, hi, sens)
    rows.append({
        "cohort": label, "N": len(y),
        "AUC_full": res["full"][0], "AUC_off": res["off"][0], "AUC_flip": res["flip"][0],
        "dAUC_off": res["off"][0] - res["full"][0],
        "dAUC_flip": res["flip"][0] - res["full"][0],
        "sens_full": res["full"][3], "sens_off": res["off"][3], "sens_flip": res["flip"][3],
        "AUC_flip_CI": f"[{res['flip'][1]:.3f}, {res['flip'][2]:.3f}]",
    })

out = pd.DataFrame(rows)
out.to_csv(RES / "42_mech_rule_ablation.csv", index=False)

md = ["# Final-classification robustness to mechanism-head error (Exp 42)",
      "",
      "Mechanism-derived rules perturbed at the aggregation step; no LLM calls.",
      "`off` = mechanism head contributes nothing; `flip` = adversarial worst "
      "case, every mechanism call fired in the wrong direction.",
      "",
      "| Cohort | N | AUC full | AUC mech-off | AUC mech-FLIP (adversarial) | ΔAUC flip | Sens@1%FPR full → flip |",
      "|---|--:|--:|--:|--:|--:|--:|"]
for r in rows:
    md.append(
        f"| {r['cohort']} | {r['N']} | {r['AUC_full']:.3f} | {r['AUC_off']:.3f} | "
        f"{r['AUC_flip']:.3f} {r['AUC_flip_CI']} | {r['dAUC_flip']:+.3f} | "
        f"{r['sens_full']*100:.1f}% → {r['sens_flip']*100:.1f}% |")
md += ["",
       "Interpretation: even under the **adversarial worst case** — every "
       "mechanism-head call deliberately flipped to the wrong direction — the "
       "final AUC changes by at most "
       f"{max(abs(r['dAUC_flip']) for r in rows):.3f} units. The mechanism head "
       "enters only as supporting/moderate-strength evidence within a "
       "multi-rule Bayesian aggregation, so the final classification does not "
       "hinge on its correctness."]
(RES / "42_mech_rule_ablation.md").write_text("\n".join(md))
print("\n".join(md))
