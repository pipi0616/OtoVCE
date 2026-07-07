"""Experiment 40 — Mechanism head accuracy validation.

Gold standard: mechanism_labels.csv (491 variants with curated wet-lab
evidence from Wasano 2019 / GJB2 lit / KCNQ4 MAVE / MYO7A MAVE).

PLM predictions: plm_mech_LOF, plm_mech_DN, plm_mech_trafficking,
plm_mech_transport_LOF columns from step1_enrich outputs.

Mapping gold-standard labels → 4 PLM classes:
  motor_LOF / tail_LOF / FERM2_cargo_LOF / MyTH4_LOF / IQ_LOF / LOF → LOF
  trafficking                                                         → trafficking
  DN_gating / DN                                                      → DN
  transport_LOF                                                       → transport_LOF
  functional  (WT-like / benign)                                      → EXCLUDED

Outputs:
  40_mech_head_confusion.csv       — per-variant pred vs truth
  40_mech_head_metrics.md          — accuracy, per-class precision/recall,
                                     Cohen's κ, confusion matrix
"""

from pathlib import Path
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score,
    classification_report, confusion_matrix,
)

ROOT  = Path(__file__).resolve().parents[1]
GT_CSV = Path("/Users/pipi/Projects/QAFI_Paper/hearing/data/external/mechanism_labels.csv")
ENRICH_DIR = ROOT / "step1_enrich/outputs"
OUT   = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

# ── Mapping fine-grained gold-standard labels → 4 PLM classes ──────────────
LABEL_MAP = {
    "LOF":            "LOF",
    "motor_LOF":      "LOF",
    "tail_LOF":       "LOF",
    "FERM2_cargo_LOF":"LOF",
    "MyTH4_LOF":      "LOF",
    "IQ_LOF":         "LOF",
    "trafficking":    "trafficking",
    "DN":             "DN",
    "DN_gating":      "DN",
    "transport_LOF":  "transport_LOF",
    "functional":     None,   # WT-like, not a pathogenic mechanism class → exclude
}

PLM_MECH_COLS = ["plm_mech_LOF", "plm_mech_DN",
                 "plm_mech_trafficking", "plm_mech_transport_LOF"]
PLM_CLASS_NAMES = ["LOF", "DN", "trafficking", "transport_LOF"]

# ── Load all enriched CSVs (train + val*) ──────────────────────────────────
all_files = (
    [ENRICH_DIR / "enriched_train.csv"] +
    sorted(ENRICH_DIR.glob("enriched_val_*.csv"))
)
dfs = [pd.read_csv(f, low_memory=False) for f in all_files]
all_data = pd.concat(dfs, ignore_index=True)

# Keep only rows with PLM mechanism predictions
has_plm = all_data[PLM_MECH_COLS[0]].notna()
all_data = all_data[has_plm][["gene", "protein_change"] + PLM_MECH_COLS].copy()
all_data = all_data.drop_duplicates(subset=["gene", "protein_change"])
print(f"Variants with PLM mech predictions: {len(all_data)}")

# ── Load gold standard ─────────────────────────────────────────────────────
gt = pd.read_csv(GT_CSV)
gt["gt_class"] = gt["mechanism_class"].map(LABEL_MAP)
gt_valid = gt[gt["gt_class"].notna()].copy()   # drop 'functional'
print(f"Gold-standard variants (after excluding 'functional'): {len(gt_valid)}")
print(f"GT class distribution:\n{gt_valid['gt_class'].value_counts()}")

# ── Merge ──────────────────────────────────────────────────────────────────
merged = gt_valid.merge(all_data, on=["gene", "protein_change"], how="inner")
print(f"\nVariants in both GT and PLM data: {len(merged)}")

# PLM top mechanism
merged["plm_top_mech"] = (
    merged[PLM_MECH_COLS]
    .idxmax(axis=1)
    .str.replace("plm_mech_", "")
)

# Remap transport_LOF → transport_LOF (already correct column name suffix)
# Column: plm_mech_transport_LOF → suffix = "transport_LOF" ✓

# ── Compute metrics ────────────────────────────────────────────────────────
y_true = merged["gt_class"].values
y_pred = merged["plm_top_mech"].values

acc   = accuracy_score(y_true, y_pred)
kappa = cohen_kappa_score(y_true, y_pred)

labels_present = sorted(set(y_true) | set(y_pred))
cm = confusion_matrix(y_true, y_pred, labels=labels_present)
report = classification_report(y_true, y_pred, labels=labels_present,
                                zero_division=0)

print(f"\n=== Mechanism Head Accuracy ===")
print(f"N = {len(merged)}")
print(f"Overall accuracy : {acc*100:.1f}%")
print(f"Cohen's κ        : {kappa:.3f}")
print()
print("Classification report:")
print(report)
print("Confusion matrix (rows=true, cols=pred):")
cm_df = pd.DataFrame(cm, index=labels_present, columns=labels_present)
print(cm_df)

# ── Bootstrap 95% CI for accuracy ─────────────────────────────────────────
rng = np.random.default_rng(42)
n_boot = 10_000
boot_accs = []
for _ in range(n_boot):
    idx = rng.integers(0, len(merged), size=len(merged))
    boot_accs.append(accuracy_score(y_true[idx], y_pred[idx]))
ci_lo, ci_hi = np.percentile(boot_accs, [2.5, 97.5])
print(f"\nBootstrap 95% CI for accuracy: [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]")

# ── Save per-variant results ───────────────────────────────────────────────
merged_out = merged[
    ["gene", "protein_change", "mechanism_class", "gt_class", "plm_top_mech"]
    + PLM_MECH_COLS
].copy()
merged_out["correct"] = merged_out["gt_class"] == merged_out["plm_top_mech"]
merged_out.to_csv(OUT / "40_mech_head_confusion.csv", index=False)
print(f"\nWrote {OUT/'40_mech_head_confusion.csv'}")

# ── Write markdown metrics ─────────────────────────────────────────────────
md_lines = [
    "# Mechanism Head Validation — Experiment 40",
    "",
    f"**N** = {len(merged)} variants with curated wet-lab mechanism labels",
    f"*Sources:* Wasano et al. 2019 (SLC26A4, PMID 31599023); GJB2 literature; KCNQ4 MAVE; MYO7A MAVE",
    "",
    "## Class mapping (gold-standard → PLM 4-class)",
    "| Gold-standard label | PLM class |",
    "|---|---|",
    "| LOF, motor_LOF, tail_LOF, FERM2_cargo_LOF, MyTH4_LOF, IQ_LOF | LOF |",
    "| trafficking | trafficking |",
    "| DN, DN_gating | DN |",
    "| transport_LOF | transport_LOF |",
    "| functional (WT-like) | *excluded* |",
    "",
    "## Summary metrics",
    f"| Metric | Value |",
    "|---|---|",
    f"| Overall accuracy | **{acc*100:.1f}%** (95% CI {ci_lo*100:.1f}–{ci_hi*100:.1f}%) |",
    f"| Cohen's κ | **{kappa:.3f}** |",
    "",
    "## Confusion matrix",
    "",
]
# Confusion matrix as markdown table
header = "| True↓ / Pred→ | " + " | ".join(labels_present) + " |"
sep    = "|---|" + "---|" * len(labels_present)
md_lines += [header, sep]
for i, lbl in enumerate(labels_present):
    row_str = f"| **{lbl}** | " + " | ".join(str(v) for v in cm[i]) + " |"
    md_lines.append(row_str)

md_lines += [
    "",
    "## Per-class metrics",
    "```",
    report,
    "```",
]

with open(OUT / "40_mech_head_metrics.md", "w") as f:
    f.write("\n".join(md_lines))
print(f"Wrote {OUT/'40_mech_head_metrics.md'}")
