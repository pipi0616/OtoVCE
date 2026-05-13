"""Figure 5 — Clinical applications: VUS triage and ClinGen-VCEP concordance.

Story arc (4 panels):
  A. VUS triage tier distribution (Story A)        — what comes out of the pipe
  B. Easy-rescue precision with 95% CI             — what the top tier means
  C. Top-N hit-rate curves vs predictors           — ranking power on VUS rescue pool
  D. Concordance with ClinGen-VCEP curation        — agreement with expert panel
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "main"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from style import PALETTE, apply_style

apply_style()

OTOVCE = PALETTE["OtoVCE"]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0, 0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    spread = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0, centre - spread), min(1, centre + spread)


# ─── Panel A — VUS triage flow (combined) ──────────────────────────
def panel_A_triage(ax):
    summary = pd.read_csv(ROOT / "step5_experiments/results/21_triage_summary.csv")

    total = int(summary.VUS_total.sum())
    total_y1 = int(summary["VUS_y=1"].sum())
    easy_n = int(summary["easy_rescue (1 supp)"].sum())
    easy_y1 = int(summary["easy_rescue_y=1"].sum())
    feasible_n = int(summary["feasible (≤moderate)"].sum())
    feasible_y1 = int(summary["feasible_y=1"].sum())
    deep_n = int(summary["deep_curation (≥5 pts)"].sum())
    hard_n = total - feasible_n - deep_n
    feasible_only_n = feasible_n - easy_n
    feasible_only_y1 = feasible_y1 - easy_y1

    # Tiers in order; for each store (label, count, y1_count)
    tiers = [
        ("Easy rescue\n(1-supp from LP)",       easy_n,          easy_y1,           OTOVCE),
        ("Feasible\n(≤ moderate gap)",          feasible_only_n, feasible_only_y1,  "#BC6C25"),
        ("Deep curation\n(≥ 5 pts)",            deep_n,          None,              "#A89B8C"),
        ("Remaining VUS",                       hard_n,          None,              "#D8D2CB"),
    ]

    # Single horizontal stacked bar
    y = 0
    left = 0
    bar_h = 0.55
    for label, n, y1, color in tiers:
        ax.barh(y, n, left=left, height=bar_h, color=color, linewidth=0)
        cx = left + n / 2
        is_light = color == "#D8D2CB"
        txt_color = "#1f2937" if is_light else "white"

        # Inside-bar primary count (centered)
        ax.text(cx, y + 0.06, f"{n}", ha="center", va="center",
                fontsize=12, fontweight="bold", color=txt_color)
        if y1 is not None:
            pct = y1 / n * 100
            ax.text(cx, y - 0.13, f"{pct:.0f}% P/LP", ha="center", va="center",
                    fontsize=8.5, color=txt_color)

        # Tier label ABOVE the bar with leader for thin segments
        if n / total > 0.10:
            ax.text(cx, y + bar_h/2 + 0.18, label, ha="center", va="bottom",
                    fontsize=9, color="#1f2937", linespacing=1.2)
        else:
            # Thin segment: stagger label height to avoid collision with neighbors
            stagger = 0.95 if (left + n) < total * 0.3 else 0.55
            ax.annotate(label, xy=(cx, y + bar_h/2),
                        xytext=(cx, y + stagger),
                        ha="center", va="bottom", fontsize=9,
                        color="#1f2937", linespacing=1.2,
                        arrowprops=dict(arrowstyle="-", color="#9ca3af",
                                        linewidth=0.6))
        left += n

    ax.set_xlim(0, total)
    ax.set_ylim(-0.7, 1.6)
    ax.set_yticks([])
    ax.set_xlabel(f"Variants in VUS pool (combined N = {total:,})")
    ax.set_title("A    VUS triage tier flow", loc="left")
    for spine_name in ["left", "right", "top"]:
        ax.spines[spine_name].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(False)


# ─── Panel B — Easy-rescue precision vs ranked-predictor top-N ─────
def panel_B_easy_precision(ax):
    summary = pd.read_csv(ROOT / "step5_experiments/results/21_triage_summary.csv")
    cmp = pd.read_csv(ROOT / "step5_experiments/results/23_story_A_comparison.csv")
    n_easy = int(summary["easy_rescue (1 supp)"].sum())
    y1_easy = int(summary["easy_rescue_y=1"].sum())
    p_fr, lo_fr, hi_fr = wilson(y1_easy, n_easy)
    print(f"  Easy-rescue: {y1_easy}/{n_easy} = {p_fr*100:.1f}% [{lo_fr*100:.1f}, {hi_fr*100:.1f}]")

    # Compare to predictor-only top-200 (closest to N=211)
    name_map = {
        "Framework p_post":   "OtoVCE (top-200)",
        "HHL multi-task PLM": "HL-PLM (top-200)",
        "REVEL":              "REVEL (top-200)",
        "AlphaMissense":      "AlphaMissense (top-200)",
        "CADD":               "CADD (top-200)",
        "ESM1b rank":         "ESM1b (top-200)",
    }
    rows = [{"label": "OtoVCE\neasy-rescue\n(rule-based)",
             "tool":  "OtoVCE",
             "n": n_easy, "y1": y1_easy,
             "precision": p_fr * 100, "lo": (p_fr - lo_fr) * 100, "hi": (hi_fr - p_fr) * 100,
             "highlight": True}]
    for method, label in name_map.items():
        sub = cmp[(cmp.method == method) & (cmp.top_N == 200)]
        if not len(sub):
            continue
        n = int(sub.iloc[0].top_N)
        y1 = int(sub.iloc[0]["y=1_in_top_N"])
        p, lo, hi = wilson(y1, n)
        tool = method.replace("Framework p_post", "OtoVCE") \
                     .replace("HHL multi-task PLM", "HL-PLM") \
                     .replace("ESM1b rank", "ESM1b")
        rows.append({"label": f"{tool}\ntop-200\n(score-rank)",
                     "tool":  tool, "n": n, "y1": y1,
                     "precision": p * 100, "lo": (p - lo) * 100, "hi": (hi - p) * 100,
                     "highlight": False})
    plot_df = pd.DataFrame(rows)
    plot_df = plot_df.sort_values("precision", ascending=False).reset_index(drop=True)

    x = np.arange(len(plot_df))
    colors = [OTOVCE if h else PALETTE.get(t, "#94a3b8")
              for h, t in zip(plot_df.highlight, plot_df.tool)]
    ax.bar(x, plot_df.precision, color=colors, edgecolor="white", linewidth=0.6,
           width=0.62, alpha=0.95)
    ax.errorbar(x, plot_df.precision, yerr=[plot_df.lo, plot_df.hi], fmt="none",
                color="#1f2937", capsize=3.5, linewidth=1)
    for i, r in plot_df.iterrows():
        ax.text(i, r.precision + r.hi + 0.6, f"{r.precision:.1f}%",
                ha="center", fontsize=9.5, fontweight="bold", color="#1f2937")
        ax.text(i, 84, f"{r.y1}/{r.n}", ha="center", fontsize=7.5, color="#6b7280")

    ax.set_xticks(x); ax.set_xticklabels(plot_df.label, fontsize=8.5)
    ax.set_ylim(82, 105)
    ax.set_ylabel("Precision: true P/LP among call set (%)")
    ax.set_title("B    Top tier precision: rule-based vs score-ranked", loc="left")


# ─── Panel C — Top-N hit-rate ───────────────────────────────────────
def panel_C_top_n(ax):
    cmp = pd.read_csv(ROOT / "step5_experiments/results/23_story_A_comparison.csv")
    cmp = cmp[cmp.method.isin(["Framework p_post", "HHL multi-task PLM",
                                "REVEL", "AlphaMissense", "ESM1b rank", "CADD"])]
    rename = {"Framework p_post": "OtoVCE", "HHL multi-task PLM": "HL-PLM",
              "ESM1b rank": "ESM1b"}
    cmp.method = cmp.method.replace(rename)

    for tool in ["OtoVCE", "HL-PLM", "REVEL", "AlphaMissense", "ESM1b", "CADD"]:
        sub = cmp[cmp.method == tool].sort_values("top_N")
        if not len(sub):
            continue
        is_fr = tool == "OtoVCE"
        ax.plot(sub.top_N, sub.hit_rate_pct,
                color=PALETTE[tool],
                marker="o", markersize=5,
                linewidth=2.4 if is_fr else 1.5,
                alpha=1.0 if is_fr else 0.85,
                zorder=10 if is_fr else 5,
                label=tool)
    ax.set_xscale("log")
    ax.set_xlabel("Top-N retrieved (rank by score)")
    ax.set_ylabel("Hit rate (true P/LP among top-N, %)")
    ax.set_xticks([50, 100, 200, 500, 1000])
    ax.set_xticklabels([50, 100, 200, 500, 1000])
    ax.set_ylim(80, 102)
    ax.set_title("C    Top-N hit-rate on VUS rescue pool (N = 2,389)", loc="left")
    ax.legend(loc="lower left", fontsize=9, ncol=2, handlelength=1.6)


# ─── Panel D — ClinGen-VCEP confusion ──────────────────────────────
def panel_D_clingen(ax):
    df = pd.read_csv(ROOT / "step5_experiments/results/31_chapter_K_clingen_vcep.csv")
    df = df.drop_duplicates(["gene", "protein_change"]).copy()

    classes = ["P/LP", "VUS", "B/LB"]
    df["expert_3"] = pd.Categorical(df.expert_3, categories=classes, ordered=True)
    df["framework_3"] = pd.Categorical(df.framework_3, categories=classes, ordered=True)
    ct = pd.crosstab(df.expert_3, df.framework_3, dropna=False).reindex(
        index=classes, columns=classes, fill_value=0)
    counts = ct.values
    n_total = counts.sum()
    diag = sum(counts[i, i] for i in range(3))
    direction_agree = diag / n_total
    kappa = cohen_kappa_score(df.expert_3, df.framework_3)

    cmap = plt.cm.YlOrRd
    vmax = counts.max() * 1.05
    im = ax.imshow(counts, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = counts[i, j]
            color = "white" if v > vmax * 0.5 else "#1f2937"
            ax.text(j, i, str(v), ha="center", va="center",
                    fontsize=14, fontweight="bold", color=color)
    ax.set_xticks(range(3)); ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticks(range(3)); ax.set_yticklabels(classes, fontsize=10)
    ax.set_xlabel("OtoVCE classification")
    ax.set_ylabel("ClinGen-VCEP expert")
    ax.set_title(f"D    ClinGen-VCEP concordance (N = {n_total}, κ = {kappa:.2f})",
                 loc="left")

    # Marginal sums
    for j in range(3):
        ax.text(j, 2.7, f"Σ = {counts[:, j].sum()}", ha="center", fontsize=8.5,
                color="#6b7280")
    for i in range(3):
        ax.text(-0.7, i, f"Σ = {counts[i, :].sum()}", ha="right", va="center",
                fontsize=8.5, color="#6b7280")
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(2.6, -0.6)


def main():
    fig = plt.figure(figsize=(14.5, 10.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.30,
                  left=0.08, right=0.97, top=0.94, bottom=0.07)

    panel_A_triage(fig.add_subplot(gs[0, 0]))
    panel_B_easy_precision(fig.add_subplot(gs[0, 1]))
    panel_C_top_n(fig.add_subplot(gs[1, 0]))
    panel_D_clingen(fig.add_subplot(gs[1, 1]))

    fig.savefig(OUT / "fig5.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig5.png", dpi=300, bbox_inches="tight")
    print(f"saved → {OUT / 'fig5.pdf'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
