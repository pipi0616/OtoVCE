"""Figure 2 — Classification performance on val_temporal_extended (N=1,885).

Story arc (4 panels):
  A. ROC, zoomed to FPR <= 0.20             — visual ranking
  B. AUC with bootstrap 95% CI               — quantification
  C. Sensitivity at FPR = 1%, 2%, 5%         — operating-point comparison
  D. Decision curve analysis (common cohort) — net clinical benefit
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "main"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from style import PALETTE, OTOVCE, apply_style

apply_style()

TOOLS = [
    ("OtoVCE",     "p_post_step3",       1),
    ("HL-PLM",        "plm_pred_pb",        1),
    ("AlphaMissense", "mv_am_score",        1),
    ("REVEL",         "final_revel",        1),
    ("CADD",          "final_cadd",         1),
    ("EVE",           "mv_eve_score",       1),
    ("ESM1b",         "mv_esm1b_score",    -1),
    ("PrimateAI",     "mv_primateai_score", 1),
]


def load_data():
    agg = pd.read_csv(ROOT / "step3_llm/outputs/aggregated_val_temporal_extended.csv",
                      low_memory=False)
    enr = pd.read_csv(ROOT / "step1_enrich/outputs/enriched_val_temporal_extended.csv",
                      low_memory=False)
    keep = ["gene", "protein_change", "final_revel", "final_cadd", "plm_pred_pb",
            "mv_eve_score", "mv_esm1b_score", "mv_primateai_score", "mv_am_score"]
    df = agg[["gene", "protein_change", "y", "p_post_step3"]].merge(
        enr[keep], on=["gene", "protein_change"], how="left")
    return df[df.y.isin([0, 1])].copy().reset_index(drop=True)


def sens_at_fpr(y, score, target):
    fpr, tpr, _ = roc_curve(y, score)
    if target < fpr.min():
        return 0.0
    idx = np.searchsorted(fpr, target, side="right") - 1
    return float(tpr[max(0, idx)])


def boot_auc(y, score, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s = np.asarray(score)
    boots = []
    for _ in range(n):
        ix = rng.integers(0, len(y), size=len(y))
        if len(set(y[ix])) < 2:
            continue
        boots.append(roc_auc_score(y[ix], s[ix]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


# ─── Panel A — ROC ──────────────────────────────────────────────────
def panel_A_roc(ax, df):
    for name, col, sgn in TOOLS:
        sub = df[df[col].notna()]
        if len(sub) < 100:
            continue
        score = sgn * sub[col]
        fpr, tpr, _ = roc_curve(sub.y, score)
        auc = roc_auc_score(sub.y, score)
        is_fr = name == "OtoVCE"
        ax.plot(fpr, tpr,
                linewidth=2.4 if is_fr else 1.3,
                color=PALETTE[name],
                alpha=1.0 if is_fr else 0.78,
                zorder=10 if is_fr else 5,
                label=f"{name} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.6, alpha=0.30, zorder=1)
    ax.set_xlim(-0.005, 0.20)
    ax.set_ylim(0.0, 1.005)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("Sensitivity")
    ax.set_title("A    ROC curves", loc="left")
    ax.legend(loc="lower right", title="AUC", fontsize=8.5,
              title_fontsize=9, handlelength=1.6)


# ─── Panel B — AUC + 95% CI ─────────────────────────────────────────
def panel_B_auc_ci(ax, df):
    rows = []
    for name, col, sgn in TOOLS:
        sub = df[df[col].notna()]
        if len(sub) < 100:
            continue
        score = sgn * sub[col]
        auc = roc_auc_score(sub.y, score)
        lo, hi = boot_auc(sub.y, score)
        rows.append({"tool": name, "AUC": auc, "lo": lo, "hi": hi, "N": len(sub)})

    plot_df = pd.DataFrame(rows).sort_values("AUC", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot_df))
    colors = [PALETTE[t] for t in plot_df.tool]

    ax.barh(y, plot_df.AUC, color=colors, alpha=0.92,
            edgecolor="white", linewidth=1.0, height=0.66)
    ax.errorbar(plot_df.AUC, y,
                xerr=[plot_df.AUC - plot_df.lo, plot_df.hi - plot_df.AUC],
                fmt="none", color="#1f2937", capsize=3, linewidth=1)
    for i, r in plot_df.iterrows():
        ax.text(r.hi + 0.004, i, f"{r.AUC:.3f}",
                va="center", fontsize=9, fontweight="bold", color="#1f2937")
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df.tool, fontsize=10)
    ax.set_xlim(0.84, 1.04)
    ax.set_xlabel("AUC (bootstrap 95% CI)")
    ax.set_title("B    AUC ranking", loc="left")


# ─── Panel C — Sens at FPR = 1%, 2%, 5% ─────────────────────────────
def panel_C_sens_fpr(ax, df):
    rows = []
    for name, col, sgn in TOOLS:
        sub = df[df[col].notna()]
        if len(sub) < 100:
            continue
        s = sgn * sub[col]
        for fpr_target, label in [(0.01, "1%"), (0.02, "2%"), (0.05, "5%")]:
            rows.append({"tool": name, "fpr": label, "sens": sens_at_fpr(sub.y, s, fpr_target)})
    plot_df = pd.DataFrame(rows)

    # Order tools by AUC (descending)
    aucs = []
    for name, col, sgn in TOOLS:
        sub = df[df[col].notna()]
        if len(sub) < 100:
            continue
        aucs.append((name, roc_auc_score(sub.y, sgn * sub[col])))
    order = [n for n, _ in sorted(aucs, key=lambda x: -x[1])]

    fpr_levels = ["1%", "2%", "5%"]
    n_tools = len(order)
    width = 0.27
    x = np.arange(n_tools)
    for i, fpr_label in enumerate(fpr_levels):
        sens_vals = [plot_df[(plot_df.tool == t) & (plot_df.fpr == fpr_label)].sens.iloc[0] * 100
                     for t in order]
        offset = (i - 1) * width
        alpha = 0.50 + 0.22 * i
        ax.bar(x + offset, sens_vals, width=width,
               color=[PALETTE[t] for t in order],
               alpha=alpha, edgecolor="white", linewidth=0.6,
               label=f"FPR = {fpr_label}")
        for j, v in enumerate(sens_vals):
            ax.text(x[j] + offset, v + 1.4, f"{v:.0f}",
                    ha="center", fontsize=7.5, color="#374151")

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Sensitivity (%)")
    ax.set_ylim(0, 108)
    ax.set_title("C    Sensitivity at FPR = 1%, 2%, 5%", loc="left")
    ax.legend(loc="upper right", fontsize=8.5, ncol=1,
              handlelength=1.4, frameon=False)


# ─── Panel D — Decision Curve Analysis ──────────────────────────────
def panel_D_dca(ax):
    dca = pd.read_csv(ROOT / "step5_experiments/results/43_fig2_dca_common_cohort.csv")
    n_common = 829
    prevalence = 0.556

    plot_order = [
        "treat-all",
        "PrimateAI", "ESM1b", "EVE", "CADD", "AlphaMissense", "REVEL", "HL-PLM",
        "OtoVCE",
    ]
    style_for = {
        "treat-all":  dict(color="#9ca3af", linestyle=(0, (3, 2)), linewidth=1.0, alpha=0.85, label="Treat all"),
        "treat-none": dict(color="#9ca3af", linestyle=(0, (1, 2)), linewidth=1.0, alpha=0.85, label="Treat none"),
    }
    for tool in plot_order:
        sub = dca[dca.tool == tool].sort_values("threshold")
        if not len(sub):
            continue
        if tool in style_for:
            ax.plot(sub.threshold, sub.net_benefit, **style_for[tool], zorder=2)
        else:
            is_fr = tool == "OtoVCE"
            ax.plot(sub.threshold, sub.net_benefit,
                    color=PALETTE[tool],
                    linewidth=2.4 if is_fr else 1.3,
                    alpha=1.0 if is_fr else 0.78,
                    zorder=10 if is_fr else 4,
                    label=tool)

    # Treat-none = 0 (label for legend)
    ax.axhline(0, color="#9ca3af", linestyle=(0, (1, 2)), linewidth=1.0, alpha=0.85,
               label="Treat none")
    ax.set_xlim(0.0, 0.50)
    ax.set_ylim(-0.05, 0.60)
    ax.set_xlabel("Decision threshold (probability)")
    ax.set_ylabel("Net benefit")
    ax.set_title(f"D    Decision-curve analysis (common cohort, N={n_common})", loc="left")
    # Custom legend ordering — Framework first
    handles, labels = ax.get_legend_handles_labels()
    order = ["OtoVCE", "HL-PLM", "REVEL", "AlphaMissense",
             "EVE", "CADD", "ESM1b", "PrimateAI", "Treat all", "Treat none"]
    by_label = dict(zip(labels, handles))
    sorted_pairs = [(by_label[k], k) for k in order if k in by_label]
    if sorted_pairs:
        h, l = zip(*sorted_pairs)
        ax.legend(h, l, loc="lower left", fontsize=8.0, ncol=2,
                  handlelength=1.6, columnspacing=1.0)


def main():
    df = load_data()
    print(f"loaded N={len(df)}, prevalence={df.y.mean():.3f}")

    fig = plt.figure(figsize=(14.5, 10.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28,
                  left=0.07, right=0.97, top=0.94, bottom=0.07)

    panel_A_roc(fig.add_subplot(gs[0, 0]), df)
    panel_B_auc_ci(fig.add_subplot(gs[0, 1]), df)
    panel_C_sens_fpr(fig.add_subplot(gs[1, 0]), df)
    panel_D_dca(fig.add_subplot(gs[1, 1]))

    fig.savefig(OUT / "fig2.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig2.png", dpi=300, bbox_inches="tight")
    print(f"saved → {OUT / 'fig2.pdf'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
