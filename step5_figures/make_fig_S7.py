"""Supplementary Figure S7 — Mechanism-head validation and robustness.

S7a  Confusion matrix of the PLM mechanism head vs 137 wet-lab-curated
     mechanisms; annotated with 4-class accuracy and the collapsed
     loss-type-vs-DN axis accuracy the framework actually consumes.
S7b  Final-classification AUC on the three validation cohorts under the
     mechanism rule full / removed / adversarially flipped (every call wrong).

Data:
  step5_experiments/results/40_mech_head_confusion.csv
  step5_experiments/results/42_mech_rule_ablation.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from style import apply_style, FRAMEWORK, OTOVCE  # noqa: E402

apply_style()
RES = ROOT / "step5_experiments/results"
OUT = HERE / "figures" / "supp"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = ["DN", "LOF", "trafficking", "transport_LOF"]

# ── data ────────────────────────────────────────────────────────────────
conf = pd.read_csv(RES / "40_mech_head_confusion.csv")
cm = np.zeros((4, 4), dtype=int)
idx = {l: i for i, l in enumerate(LABELS)}
for _, r in conf.iterrows():
    cm[idx[r["gt_class"]], idx[r["plm_top_mech"]]] += 1
acc4 = np.trace(cm) / cm.sum()
# collapsed loss-type vs DN axis
LOSS = {"LOF", "trafficking", "transport_LOF"}
axis_correct = sum(
    ((r["gt_class"] in LOSS) == (r["plm_top_mech"] in LOSS))
    for _, r in conf.iterrows()
)
acc_axis = axis_correct / len(conf)

abl = pd.read_csv(RES / "42_mech_rule_ablation.csv")

# ── figure ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(13.5, 5.6))
gs = GridSpec(1, 2, figure=fig, wspace=0.34,
              left=0.08, right=0.97, top=0.87, bottom=0.15, width_ratios=[1.0, 1.15])

# Panel A — confusion matrix
ax = fig.add_subplot(gs[0, 0])
wine_cmap = LinearSegmentedColormap.from_list("wine", ["#ffffff", FRAMEWORK])
im = ax.imshow(cm, cmap=wine_cmap, vmin=0, vmax=cm.max())
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(LABELS, rotation=30, ha="right", fontsize=8.5)
ax.set_yticklabels(LABELS, fontsize=8.5)
ax.set_xlabel("Predicted mechanism", fontsize=9.5)
ax.set_ylabel("Wet-lab-curated mechanism", fontsize=9.5)
ax.grid(False)
for i in range(4):
    for j in range(4):
        v = cm[i, j]
        ax.text(j, i, str(v), ha="center", va="center", fontsize=11,
                color="white" if v > cm.max() * 0.5 else "#1f2937",
                fontweight="bold" if i == j else "normal")
ax.set_title("A    Mechanism head vs 137 wet-lab mechanisms", loc="left")
ax.text(0.0, -0.30,
        f"4-class accuracy = {acc4*100:.1f}%   ·   "
        f"loss-type vs DN axis (consumed by rule) = {acc_axis*100:.1f}%",
        transform=ax.transAxes, fontsize=9, color="#374151", fontweight="bold")

# Panel B — final-classification robustness under mechanism perturbation
ax = fig.add_subplot(gs[0, 1])
cohorts = abl["cohort"].tolist()
nice = [c.replace(" hold-out", "\nhold-out").replace(" strong", "\nstrong")
        .replace("post-2024 ClinVar", "post-2024\nClinVar") for c in cohorts]
x = np.arange(len(cohorts)); width = 0.26
bars = [
    ("AUC_full", "full mechanism rule", OTOVCE),
    ("AUC_off",  "mechanism removed",   "#A89B8C"),
    ("AUC_flip", "adversarial: every call wrong", "#A03939"),
]
for k, (col, lab, color) in enumerate(bars):
    off = (k - 1) * width
    ax.bar(x + off, abl[col], width, color=color, alpha=0.92,
           edgecolor="white", linewidth=0.6, label=lab)
    for i, v in enumerate(abl[col]):
        ax.text(i + off, v + 0.002, f"{v:.3f}", ha="center", fontsize=7.3,
                color=color, fontweight="bold" if k != 1 else "normal", rotation=0)
ax.set_xticks(x); ax.set_xticklabels(nice, fontsize=8.5)
ax.set_ylabel("Final-classification AUC")
ax.set_ylim(0.85, 1.01)
ax.legend(loc="lower center", fontsize=8, frameon=False, ncol=1)
ax.set_title("B    Final call is robust to mechanism-head error", loc="left")
ax.text(0.0, -0.22,
        "Even under the adversarial worst case (every mechanism call flipped "
        "wrong), AUC changes by ≤ 0.030.",
        transform=ax.transAxes, fontsize=8.5, color="#374151")

fig.suptitle("Supplementary Figure S7.    Mechanism-head validation and "
             "robustness of the final classification to mechanism error",
             fontsize=11, fontweight="bold", x=0.08, ha="left", y=0.975)
fig.savefig(OUT / "supp_S7.pdf", bbox_inches="tight")
fig.savefig(OUT / "supp_S7.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"saved supp S7 -> {OUT/'supp_S7.png'}")
print(f"  4-class acc {acc4*100:.1f}% | axis acc {acc_axis*100:.1f}%")
