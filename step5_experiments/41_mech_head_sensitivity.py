"""Experiment 41 — Mechanism-head reframing + cue-benefit sensitivity.

Answers Reviewer 3, comment 1 (two parts):
  (a) mechanism-head accuracy at the granularity the FRAMEWORK actually uses
      (loss-of-function-type vs dominant-negative -> recessive vs dominant),
      where trafficking<->LOF confusions are inert.
  (b) sensitivity of the mechanism-cue benefit when the predicted mechanism
      is *wrong*, via retrospective stratification of the paired A/B set
      (10_mechaware_ab.csv) against the independent wet-lab mechanism labels.

Inputs:
  results/40_mech_head_confusion.csv  (per-variant 4-class pred vs truth, N=137)
  results/10_mechaware_ab.csv         (paired mech-aware vs generic, N=1930)
  data/external/mechanism_labels.csv  (gold-standard wet-lab mechanism)

Outputs:
  results/41_mech_head_collapsed.md
  results/41_cue_sensitivity.md / .csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "step5_experiments/results"
GT_CSV = Path("/Users/pipi/Projects/QAFI_Paper/hearing/data/external/mechanism_labels.csv")

# ── (a) Collapsed accuracy on the 4-class confusion set ─────────────────────
conf = pd.read_csv(RES / "40_mech_head_confusion.csv")
# loss-of-function super-class (recessive/loss-type) vs dominant-negative
LOSS = {"LOF", "trafficking", "transport_LOF"}
def axis(x):
    return "DN" if x == "DN" else "loss-type"
conf["true_axis"] = conf["gt_class"].map(axis)
conf["pred_axis"] = conf["plm_top_mech"].map(axis)
conf["axis_correct"] = conf["true_axis"] == conf["pred_axis"]

n = len(conf)
acc4 = conf["correct"].mean()
acc_axis = conf["axis_correct"].mean()

# within-loss confusions (trafficking<->LOF<->transport): inert to the call
loss_true = conf[conf["true_axis"] == "loss-type"]
within_loss_conf = loss_true[(~loss_true["correct"]) & (loss_true["pred_axis"] == "loss-type")]

# bootstrap CI for collapsed axis accuracy
rng = np.random.default_rng(42)
vals = conf["axis_correct"].values.astype(float)
boot = [vals[rng.integers(0, n, n)].mean() for _ in range(10000)]
axis_lo, axis_hi = np.percentile(boot, [2.5, 97.5])

lines = [
    "# Mechanism head — collapsed to the granularity the framework uses",
    "",
    f"N = {n} wet-lab-labelled variants (Exp 40 set).",
    "",
    "| Granularity | Accuracy |",
    "|---|---|",
    f"| Fine-grained 4-class (LOF/DN/trafficking/transport_LOF) | {acc4*100:.1f}% |",
    f"| **Loss-type vs dominant-negative (feeds the PP4-derived rule; recessive vs dominant)** | **{acc_axis*100:.1f}% (95% CI {axis_lo*100:.1f}-{axis_hi*100:.1f}%)** |",
    "",
    f"- Of the {len(loss_true)} true loss-type variants, "
    f"{len(within_loss_conf)} were mis-called *within* the loss-of-function "
    "super-class (e.g. trafficking scored as LOF). These confusions do not "
    "change the recessive/loss-type inheritance signal the rule engine "
    "consumes and are therefore inert to the ACMG call.",
    "",
    "Interpretation: the fine-grained trafficking-vs-LOF distinction — where "
    "the head is weakest — is not the axis the framework acts on. At the "
    "loss-type-vs-dominant-negative granularity that maps onto the inheritance "
    f"pattern used by the PP4-derived rule, the head is {acc_axis*100:.1f}% accurate.",
]
(RES / "41_mech_head_collapsed.md").write_text("\n".join(lines))
print("\n".join(lines))

# ── (b) Retrospective cue-benefit sensitivity ───────────────────────────────
ab = pd.read_csv(RES / "10_mechaware_ab.csv", low_memory=False)
gt = pd.read_csv(GT_CSV)

LABEL_MAP = {
    "LOF": "LOF", "motor_LOF": "LOF", "tail_LOF": "LOF",
    "FERM2_cargo_LOF": "LOF", "MyTH4_LOF": "LOF", "IQ_LOF": "LOF",
    "trafficking": "trafficking", "DN": "DN", "DN_gating": "DN",
    "transport_LOF": "transport_LOF", "functional": None,
}
gt["gt_class"] = gt["mechanism_class"].map(LABEL_MAP)
gt = gt[gt["gt_class"].notna()][["gene", "protein_change", "gt_class"]].drop_duplicates()

m = ab.merge(gt, on=["gene", "protein_change"], how="inner")
print(f"\nA/B variants with a gold-standard mechanism label: {len(m)}")

if len(m) > 0:
    # cue used in mech-aware arm
    m["cue_axis"] = m["ma_top_mech"].map(lambda x: "DN" if x == "DN" else "loss-type")
    m["gt_axis"]  = m["gt_class"].map(lambda x: "DN" if x == "DN" else "loss-type")
    m["mech_correct_fine"] = m["ma_top_mech"] == m["gt_class"]
    m["mech_correct_axis"] = m["cue_axis"] == m["gt_axis"]

    def benefit_table(flag_col):
        rows = []
        for correct, g in m.groupby(flag_col):
            rows.append({
                "stratum": "mechanism correct" if correct else "mechanism WRONG",
                "n": len(g),
                "mean_pmid_mechaware": g["ma_n_pmid"].mean(),
                "mean_pmid_generic": g["g_n_pmid"].mean(),
                "delta_pmid": g["ma_n_pmid"].mean() - g["g_n_pmid"].mean(),
                "quant_rate_mechaware": g["ma_has_numeric"].mean(),
                "quant_rate_generic": g["g_has_numeric"].mean(),
            })
        return pd.DataFrame(rows)

    fine = benefit_table("mech_correct_fine")
    ax = benefit_table("mech_correct_axis")
    fine.to_csv(RES / "41_cue_sensitivity.csv", index=False)

    out = ["# Cue-benefit sensitivity — retrospective stratification",
           "",
           f"Paired A/B variants (N={len(ab)}) intersected with wet-lab mechanism labels: **N={len(m)}**.",
           "",
           "## Stratified by FINE-GRAINED mechanism correctness (ma_top_mech == gold class)",
           fine.to_markdown(index=False),
           "",
           "## Stratified by AXIS correctness (loss-type vs DN)",
           ax.to_markdown(index=False),
           "",
           "Read: if delta_pmid (and quant-rate lift) stays clearly positive in the "
           "'mechanism WRONG' stratum, the cue's benefit does not depend on the head "
           "being correct -> robust to mechanism-head error."]
    (RES / "41_cue_sensitivity.md").write_text("\n".join(out))
    print("\n".join(out))
else:
    print("No overlap between A/B set and gold-standard labels -> retrospective "
          "stratification infeasible; a perturbation experiment is required.")
