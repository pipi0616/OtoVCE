"""Figure 4 — Mechanism-aware LLM evidence extraction (paired N=1,930).

Story arc (4 panels):
  A. PMIDs cited per variant — paired histogram   (quantity)
  B. Quantitative-evidence rate                    (type)
  C. ACMG strength assignments at >= moderate      (granularity)
  D. Strength as classifier vs ground truth        (correctness)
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
from style import PALETTE, apply_style

apply_style()

MECH = PALETTE["Mech-aware"]
GEN  = PALETTE["Generic"]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0, 0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    spread = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0, centre - spread), min(1, centre + spread)


def load():
    ab = pd.read_csv(ROOT / "step5_experiments/results/10_mechaware_ab.csv")
    classes = pd.read_csv(ROOT / "step5_experiments/results/41_fig4_mechaware_classification.csv")
    merged = ab.merge(classes[["gene", "protein_change", "y", "split"]],
                      on=["gene", "protein_change"], how="inner")
    merged = merged[merged.y.isin([0, 1])].copy()
    merged["ma_n_pmid"] = merged.ma_n_pmid.fillna(0).astype(int)
    merged["g_n_pmid"]  = merged.g_n_pmid.fillna(0).astype(int)
    return merged


# ─── Panel A — PMIDs per variant histogram ──────────────────────────
def panel_A_pmids(ax, df):
    bins = [0, 1, 2, 3, 4, 5, 6, 8, 12]
    centres = np.arange(len(bins) - 1)
    width = 0.40

    g_counts = pd.cut(df.g_n_pmid, bins=bins, right=False, include_lowest=True).value_counts().sort_index()
    m_counts = pd.cut(df.ma_n_pmid, bins=bins, right=False, include_lowest=True).value_counts().sort_index()

    ax.bar(centres - width/2, g_counts.values, width=width,
           color=GEN, edgecolor="white", linewidth=0.5, label="Generic")
    ax.bar(centres + width/2, m_counts.values, width=width,
           color=MECH, edgecolor="white", linewidth=0.5, label="Mech-aware")

    labels = [f"{bins[i]}" if bins[i+1]-bins[i]==1 else f"{bins[i]}–{bins[i+1]-1}"
              for i in range(len(bins)-1)]
    ax.set_xticks(centres)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel("PMIDs cited per variant")
    ax.set_ylabel("Number of variants")

    g_mean = df.g_n_pmid.mean()
    m_mean = df.ma_n_pmid.mean()
    # Means fall within the unit-width bins; bar index ≈ PMID count there
    ax.axvline(g_mean, color=GEN, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(m_mean, color=MECH, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(0.98, 0.92, f"Mean: {m_mean:.2f} vs {g_mean:.2f}   ({m_mean/g_mean:.1f}× more)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color=MECH, fontweight="bold")
    ax.set_title(f"A    PMIDs cited per variant (paired N={len(df):,})", loc="left")
    ax.legend(loc="center right", fontsize=9, frameon=False)


# ─── Panel B — Quantitative-evidence rate ───────────────────────────
def panel_B_quant(ax, df):
    g_p, g_lo, g_hi = wilson(df.g_has_numeric.sum(), len(df))
    m_p, m_lo, m_hi = wilson(df.ma_has_numeric.sum(), len(df))
    rates = [g_p * 100, m_p * 100]
    los   = [(g_p - g_lo) * 100, (m_p - m_lo) * 100]
    his   = [(g_hi - g_p) * 100, (m_hi - m_p) * 100]
    colors = [GEN, MECH]
    labels = ["Generic", "Mech-aware"]

    x = np.arange(2)
    ax.bar(x, rates, color=colors, edgecolor="white", linewidth=0.6,
           width=0.55, alpha=0.92)
    ax.errorbar(x, rates, yerr=[los, his], fmt="none", color="#1f2937",
                capsize=4, linewidth=1)
    for i, r in enumerate(rates):
        ax.text(i, r + max(his) + 0.7, f"{r:.1f}%",
                ha="center", fontsize=11, fontweight="bold", color="#1f2937")
        n = (df.ma_has_numeric if i == 1 else df.g_has_numeric).sum()
        ax.text(i, -1.6, f"{n}/{len(df)}", ha="center", fontsize=8,
                color="#6b7280")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Variants with quantitative evidence (%)")
    ax.set_ylim(0, max(rates) + max(his) + 4)
    ax.text(0.98, 0.95, f"{m_p / g_p:.1f}× higher",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color=MECH, fontweight="bold")
    ax.set_title("B    Quantitative-evidence extraction rate", loc="left")


# ─── Panel C — Strength ≥ moderate counts ──────────────────────────
def panel_C_strength(ax, df):
    order = {"none": 0, "supporting": 1, "moderate": 2, "strong": 3, "very_strong": 4}

    def count_ge(prefix, ev, threshold):
        return (df[f"{prefix}_{ev}"].map(order).fillna(0) >= threshold).sum()

    rows = []
    for ev in ["PS3", "PS4", "BS3"]:
        rows.append({"evidence": ev,
                     "Generic":    count_ge("g",  ev, 2),
                     "Mech-aware": count_ge("ma", ev, 2)})
    plot_df = pd.DataFrame(rows).set_index("evidence")

    x = np.arange(len(plot_df))
    width = 0.35
    g_vals = plot_df["Generic"].values
    m_vals = plot_df["Mech-aware"].values
    ax.bar(x - width/2, g_vals, width=width, color=GEN, edgecolor="white",
           linewidth=0.6, label="Generic")
    ax.bar(x + width/2, m_vals, width=width, color=MECH, edgecolor="white",
           linewidth=0.6, label="Mech-aware")
    for i, (g, m) in enumerate(zip(g_vals, m_vals)):
        ax.text(i - width/2, g + 5, f"{g}", ha="center", fontsize=9, color=GEN)
        ax.text(i + width/2, m + 5, f"{m}", ha="center", fontsize=9, color=MECH,
                fontweight="bold")
        if g > 0:
            ax.text(i + 0.06, max(g, m) + 22, f"{m/max(1,g):.1f}×",
                    ha="center", fontsize=9, color="#1f2937", fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(plot_df.index, fontsize=10)
    ax.set_ylabel("Variants with strength ≥ moderate")
    ax.set_ylim(0, max(m_vals.max(), g_vals.max()) + 60)
    ax.set_title("C    ACMG strength assignments at moderate or stronger", loc="left")
    ax.legend(loc="upper right", fontsize=9)


# ─── Panel D — Strength as classifier ───────────────────────────────
def panel_D_classifier(ax, df):
    order = {"none": 0, "supporting": 1, "moderate": 2, "strong": 3, "very_strong": 4}
    for prefix in ["ma", "g"]:
        for ev in ["PS3", "PS4", "BS3"]:
            df[f"{prefix}_{ev}_n"] = df[f"{prefix}_{ev}"].map(order).fillna(0)
        df[f"{prefix}_score"] = df[f"{prefix}_PS3_n"] + df[f"{prefix}_PS4_n"] - df[f"{prefix}_BS3_n"]

    y = df.y.astype(int).values
    m_score = df.ma_score.values
    g_score = df.g_score.values

    def boot(y, s, n=1000, seed=42):
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n):
            ix = rng.integers(0, len(y), size=len(y))
            if len(set(y[ix])) < 2:
                continue
            boots.append(roc_auc_score(y[ix], s[ix]))
        return np.percentile(boots, [2.5, 97.5])

    auc_m = roc_auc_score(y, m_score)
    auc_g = roc_auc_score(y, g_score)
    lo_m, hi_m = boot(y, m_score)
    lo_g, hi_g = boot(y, g_score)

    fpr_m, tpr_m, _ = roc_curve(y, m_score)
    fpr_g, tpr_g, _ = roc_curve(y, g_score)

    ax.plot(fpr_g, tpr_g, color=GEN, linewidth=2.0, alpha=0.9,
            label=f"Generic  AUC = {auc_g:.3f}\n[{lo_g:.3f}, {hi_g:.3f}]")
    ax.plot(fpr_m, tpr_m, color=MECH, linewidth=2.6, alpha=1.0,
            label=f"Mech-aware  AUC = {auc_m:.3f}\n[{lo_m:.3f}, {hi_m:.3f}]")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.5, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("Sensitivity")
    delta = auc_m - auc_g
    ax.text(0.98, 0.40, f"ΔAUC = +{delta:.2f}\n(paired bootstrap)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, fontweight="bold", color="#1f2937")
    ax.set_title("D    LLM strength score as classifier of P/LP", loc="left")
    ax.legend(loc="lower right", fontsize=9, handlelength=1.6)


def main():
    df = load()
    print(f"loaded paired N={len(df)}, y=1 frac={df.y.mean():.3f}")

    fig = plt.figure(figsize=(14.5, 10.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28,
                  left=0.07, right=0.97, top=0.94, bottom=0.07)

    panel_A_pmids(fig.add_subplot(gs[0, 0]), df)
    panel_B_quant(fig.add_subplot(gs[0, 1]), df)
    panel_C_strength(fig.add_subplot(gs[1, 0]), df)
    panel_D_classifier(fig.add_subplot(gs[1, 1]), df)

    fig.savefig(OUT / "fig4.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig4.png", dpi=300, bbox_inches="tight")
    print(f"saved → {OUT / 'fig4.pdf'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
