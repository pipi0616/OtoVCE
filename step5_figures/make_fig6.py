"""Figure 6 — Disagreement analysis: cross-tool consensus, label noise, and over-call modes.

Story arc (4 panels):
  A. 47 framework–y_label disagreements by direction
  B. Failure mode taxonomy with cross-tool consensus
  C. ClinVar external check on 9 high-consensus candidates
  D. Over-call zoom-in: collagen Gly substitutions + MYH9 motor
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "main"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from style import PALETTE, apply_style

apply_style()

OTOVCE = PALETTE["OtoVCE"]
FP_COLOR = PALETTE["y=0→Path (FP)"]
FN_COLOR = PALETTE["y=1→Benign (FN)"]


# ─── Panel A — 47 disagreements by direction × split ────────────────
def panel_A_disagreements(ax):
    fm = pd.read_csv(ROOT / "step5_experiments/results/30_chapter_L_failure_modes.csv")
    ct = pd.crosstab(fm.split, fm.dir)

    splits_in = ct.index.tolist()
    nice = {"val_temporal_extended": "temporal", "val_holdgene_otof": "holdgene_otof",
            "val_dvd_strong": "dvd_strong"}
    # Ensure all 3 splits present
    full_splits = ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]
    fp_vals = [int(ct.loc[s, "y=0→Path"]) if s in ct.index and "y=0→Path" in ct.columns else 0
               for s in full_splits]
    fn_vals = [int(ct.loc[s, "y=1→Benign"]) if s in ct.index and "y=1→Benign" in ct.columns else 0
               for s in full_splits]
    labels = [nice[s] for s in full_splits]

    x = np.arange(len(full_splits))
    width = 0.62
    ax.bar(x, fp_vals, width=width, color=FP_COLOR, edgecolor="white", linewidth=0.6,
           label=r"y=0 $\rightarrow$ P call (FP, total " + str(sum(fp_vals)) + ")")
    ax.bar(x, fn_vals, width=width, color=FN_COLOR, edgecolor="white", linewidth=0.6,
           bottom=fp_vals,
           label=r"y=1 $\rightarrow$ B call (FN, total " + str(sum(fn_vals)) + ")")
    for i, (fp, fn) in enumerate(zip(fp_vals, fn_vals)):
        if fp:
            ax.text(i, fp/2, str(fp), ha="center", va="center",
                    fontsize=10, color="white", fontweight="bold")
        if fn:
            ax.text(i, fp + fn/2, str(fn), ha="center", va="center",
                    fontsize=10, color="white", fontweight="bold")
        total = fp + fn
        if total:
            ax.text(i, total + 0.7, f"N = {total}", ha="center", fontsize=9,
                    fontweight="bold", color="#1f2937")

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Disagreements")
    ax.set_ylim(0, max(fp + fn for fp, fn in zip(fp_vals, fn_vals)) + 6)
    ax.set_title("A    47 framework–y_label disagreements", loc="left")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)


# ─── Panel B — Failure mode taxonomy with consensus ─────────────────
def panel_B_failure_modes(ax):
    fm = pd.read_csv(ROOT / "step5_experiments/results/30_chapter_L_failure_modes.csv")
    mode_short = {
        "1. Likely label noise (cross-tool consensus)":                   "Likely\nlabel noise",
        "2. Possible framework over-call (no cross-tool support)":         "Framework\nover-call",
        "3. Predictor disagreement (framework needs further evidence)":    "Predictor\ndisagreement",
        "4. Borderline / indeterminate":                                   "Borderline",
    }
    fm["mode_short"] = fm.failure_mode.map(mode_short)
    order = ["Likely\nlabel noise", "Framework\nover-call",
             "Predictor\ndisagreement", "Borderline"]

    counts = fm.groupby("mode_short").size().reindex(order)
    consensus_data = [fm[fm.mode_short == m].consensus_pct.values for m in order]

    # Background bar showing N
    ax2 = ax.twinx()
    ax2.bar(np.arange(len(order)), counts.values, color="#e5e7eb",
            width=0.62, edgecolor="white", linewidth=0.6, zorder=1)
    for i, c in enumerate(counts.values):
        ax2.text(i, c + 0.4, f"N = {c}", ha="center", fontsize=9,
                 fontweight="bold", color="#6b7280", zorder=2)
    ax2.set_ylabel("Variants in mode (count)", color="#6b7280", fontsize=9.5)
    ax2.tick_params(axis="y", labelcolor="#6b7280")
    ax2.set_ylim(0, max(counts.values) + 6)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#9ca3af")
    ax2.grid(False)

    # Boxplot of consensus per mode
    bp = ax.boxplot(consensus_data, positions=np.arange(len(order)),
                    widths=0.45, patch_artist=True, zorder=10,
                    medianprops=dict(color="#1f2937", linewidth=1.2),
                    flierprops=dict(marker="o", markersize=3,
                                    markerfacecolor="#374151", markeredgecolor="none"),
                    whiskerprops=dict(color="#374151"),
                    capprops=dict(color="#374151"))
    box_colors = [OTOVCE, "#BC6C25", "#7C5A8C", "#A89B8C"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c); patch.set_alpha(0.85); patch.set_edgecolor("white"); patch.set_linewidth(1)

    # Reference line at 75% (high-confidence threshold)
    ax.axhline(75, color="#9ca3af", linestyle="--", linewidth=0.8, alpha=0.7, zorder=3)
    ax.text(len(order) - 0.5, 78, "75% threshold",
            ha="right", fontsize=8, color="#6b7280", style="italic")

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, fontsize=9)
    ax.set_ylabel("Cross-tool consensus (%)")
    ax.set_ylim(-5, 110)
    ax.set_title("B    Failure mode taxonomy with cross-tool consensus", loc="left")
    ax.set_zorder(2); ax.patch.set_visible(False)


# ─── Panel C — 9 high-consensus candidates × ClinVar ────────────────
def panel_C_clinvar(ax):
    cv = pd.read_csv(ROOT / "step5_experiments/results/42_fig6_clinvar_consensus_tagged.csv")
    cv["label"] = cv.gene + " " + cv.protein_change
    cv["dir"] = cv.apply(lambda r: r"y=0 $\rightarrow$ P" if r.y_label == 0 else r"y=1 $\rightarrow$ B", axis=1)

    # Sort: corroborated first, then contested, contradicted, unknown
    status_rank = {"corroborated_strong": 0, "contested": 1, "corroborated_partial": 2,
                   "unknown": 3, "contradicted": 4}
    cv["rank"] = cv.status.map(status_rank)
    cv = cv.sort_values(["rank", "label"]).reset_index(drop=True)

    status_color = {
        "corroborated_strong":  "#16a34a",
        "contested":            "#16a34a",
        "corroborated_partial": "#84cc16",
        "unknown":              "#9ca3af",
        "contradicted":         "#dc2626",
    }
    status_label = {
        "corroborated_strong":  "ClinVar supports",
        "contested":            "ClinVar contested",
        "corroborated_partial": "ClinVar partial support",
        "unknown":              "Not in ClinVar",
        "contradicted":         "ClinVar agrees with y_label",
    }

    y = np.arange(len(cv))
    for i, row in cv.iterrows():
        c = status_color[row.status]
        ax.barh(i, 1, color=c, alpha=0.85, height=0.65, edgecolor="white", linewidth=0.6)
        cv_text = row.clinvar_classification if pd.notna(row.clinvar_classification) and row.clinvar_classification != "None" else "(no ClinVar entry)"
        # Truncate long ClinVar labels
        cv_text_short = str(cv_text).replace("Conflicting classifications of pathogenicity",
                                              "Conflicting (9 submitters)") \
                                     .replace("Uncertain significance; other", "VUS; other") \
                                     .replace("Uncertain significance", "VUS")
        ax.text(0.5, i, cv_text_short, ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold")

    # Variant labels on left
    ax.set_yticks(y)
    ax.set_yticklabels([f"{row.label}\n({row.dir}, framework {row.framework_class.lower()})"
                         for _, row in cv.iterrows()],
                       fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title("C    ClinVar external check on 9 high-consensus candidates", loc="left")
    ax.grid(False)
    for s in ["top", "right", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(True)

    # Legend
    handles = []
    for s in ["corroborated_strong", "corroborated_partial", "unknown", "contradicted"]:
        from matplotlib.patches import Patch
        handles.append(Patch(color=status_color[s], label=status_label[s]))
    ax.legend(handles=handles, loc="lower right", fontsize=8, ncol=1,
              frameon=False, bbox_to_anchor=(1.0, -0.18))


# ─── Panel D — Over-call zoom-in (3 cases) ──────────────────────────
def panel_D_overcall(ax):
    z = pd.read_csv(ROOT / "step5_experiments/results/47_fig6_overcall_zoom.csv")
    cases = [
        {"label": "MYH9 Tyr113Cys",     "domain": "Myosin motor"},
        {"label": "COL11A1 Gly1393Asp", "domain": "Collagen-like 6"},
        {"label": "COL11A1 Gly1150Ser", "domain": "Triple-helical region"},
    ]
    # Predictor list (renamed score for ESM1b — flip sign so "high = pathogenic")
    score_specs = [
        ("REVEL",         "final_revel",        1, 0,    1.0,   0.773),  # Pejaver moderate
        ("EVE",           "mv_eve_score",       1, 0,    1.0,   0.5),
        ("CADD",          "final_cadd",         1, 0,    40,    25),
        ("HL-PLM",        "plm_pred_pb",        1, 0,    1.0,   0.92),
        ("PrimateAI",     "mv_primateai_score", 1, 0,    1.0,   0.5),
        ("ESM1b",         "mv_esm1b_score",    -1, -25,  0,    -7.5),
    ]
    # Plot a small heat-style table: rows = cases, cols = predictors
    n_rows = len(cases)
    n_cols = len(score_specs)
    cell = np.zeros((n_rows, n_cols))
    text = np.empty((n_rows, n_cols), dtype=object)
    for i, _ in enumerate(cases):
        row = z.iloc[i]
        for j, (name, col, sgn, lo, hi, thr) in enumerate(score_specs):
            v = row[col]
            if pd.isna(v):
                text[i, j] = "n/a"
                cell[i, j] = np.nan
            else:
                signed = sgn * v
                signed_thr = sgn * thr
                # Normalize 0..1 where 1 = strongly pathogenic
                norm = (signed - sgn * lo) / (sgn * hi - sgn * lo) if (sgn * hi != sgn * lo) else 0
                cell[i, j] = max(0, min(1, norm))
                # Label as raw value
                if name == "CADD":
                    text[i, j] = f"{v:.1f}"
                elif name == "ESM1b":
                    text[i, j] = f"{v:.1f}"
                else:
                    text[i, j] = f"{v:.2f}"
    cmap = plt.cm.Reds
    masked = np.ma.masked_invalid(cell)
    ax.imshow(masked, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    for i in range(n_rows):
        for j in range(n_cols):
            v = cell[i, j]
            tc = "white" if (not np.isnan(v) and v > 0.55) else "#1f2937"
            ax.text(j, i, text[i, j], ha="center", va="center",
                    fontsize=9, color=tc, fontweight="bold")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([s[0] for s in score_specs], fontsize=9, rotation=0)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([f"{c['label']}\n{c['domain']}" for c in cases], fontsize=8.5)

    # Domain annotation: highlight the pattern
    ax.set_title("D    Framework over-call zoom-in (y=0 in DVD; ClinVar agrees with DVD)", loc="left")
    ax.text(1.02, -0.42,
            "Predictors converge pathogenic on collagen Gly substitutions / MYH9 motor;\n"
            "framework follows the computational consensus and over-calls.",
            transform=ax.transAxes, fontsize=8.5, color="#6b7280",
            style="italic", ha="right", va="top")
    ax.grid(False)


def main():
    fig = plt.figure(figsize=(15.5, 11.0))
    gs = GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.32,
                  left=0.07, right=0.97, top=0.94, bottom=0.07)

    panel_A_disagreements(fig.add_subplot(gs[0, 0]))
    panel_B_failure_modes(fig.add_subplot(gs[0, 1]))
    panel_C_clinvar(fig.add_subplot(gs[1, 0]))
    panel_D_overcall(fig.add_subplot(gs[1, 1]))

    fig.savefig(OUT / "fig6.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig6.png", dpi=300, bbox_inches="tight")
    print(f"saved → {OUT / 'fig6.pdf'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
