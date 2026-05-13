"""Figure 3 — Generalization across cohorts and memorization defense.

Story arc (4 panels):
  A. AUC across 4 splits                              — generalization scope
  B. Sensitivity at FPR = 1% across 4 splits          — operating-point transfer
  C. Head-to-head on train.csv with PLM rules off     — memorization defense
  D. Rule-only vs full pipeline on train.csv          — where the gain comes from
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


# ─── Panel A — AUC across 4 splits ──────────────────────────────────
def panel_A_auc(ax):
    df = pd.read_csv(ROOT / "step5_experiments/results/48_fig3_4splits_summary.csv")
    splits = ["val_temporal", "val_holdgene", "val_dvd_strong", "train"]
    splits_label = ["val_temporal", "val_holdgene_otof", "val_dvd_strong",
                    "PLM training cohort"]
    tools = ["OtoVCE", "HL-PLM", "REVEL", "AlphaMissense", "CADD",
             "EVE", "ESM1b", "PrimateAI"]

    pivot = df.pivot(index="tool", columns="split", values="auc").reindex(tools)
    pivot = pivot[splits]

    n_tools = len(tools)
    n_splits = len(splits)
    x = np.arange(n_tools)
    width = 0.20
    split_palette = {
        "val_temporal":   "#2F4858",
        "val_holdgene":   "#436E4F",
        "val_dvd_strong": "#BC6C25",
        "train":          OTOVCE,
    }
    for i, (split, label) in enumerate(zip(splits, splits_label)):
        offset = (i - (n_splits - 1) / 2) * width
        vals = pivot[split].values
        ax.bar(x + offset, vals, width=width, color=split_palette[split],
               edgecolor="white", linewidth=0.5, alpha=0.92, label=label)

    ax.set_xticks(x); ax.set_xticklabels(tools, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("AUC")
    ax.set_ylim(0.70, 1.06)
    ax.set_title("A    AUC across validation cohorts", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
              fontsize=8.5, ncol=4, frameon=False, handlelength=1.4,
              columnspacing=1.4)


# ─── Panel B — Sens@FPR=1% across splits ────────────────────────────
def panel_B_sens(ax):
    df = pd.read_csv(ROOT / "step5_experiments/results/48_fig3_4splits_summary.csv")
    splits = ["val_temporal", "val_holdgene", "val_dvd_strong", "train"]
    splits_label = ["val_temporal", "val_holdgene_otof", "val_dvd_strong",
                    "PLM training cohort"]
    tools = ["OtoVCE", "HL-PLM", "REVEL", "AlphaMissense", "CADD",
             "EVE", "ESM1b", "PrimateAI"]

    pivot = df.pivot(index="tool", columns="split", values="sens_fpr_01").reindex(tools)
    pivot = pivot[splits] * 100

    n_tools = len(tools)
    n_splits = len(splits)
    x = np.arange(n_tools)
    width = 0.20
    split_palette = {
        "val_temporal":   "#2F4858",
        "val_holdgene":   "#436E4F",
        "val_dvd_strong": "#BC6C25",
        "train":          OTOVCE,
    }
    for i, (split, label) in enumerate(zip(splits, splits_label)):
        offset = (i - (n_splits - 1) / 2) * width
        vals = pivot[split].values
        ax.bar(x + offset, vals, width=width, color=split_palette[split],
               edgecolor="white", linewidth=0.5, alpha=0.92, label=label)

    ax.set_xticks(x); ax.set_xticklabels(tools, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Sensitivity at FPR = 1% (%)")
    ax.set_ylim(0, 110)
    ax.set_title("B    Sensitivity at FPR = 1% across cohorts", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
              fontsize=8.5, ncol=4, frameon=False, handlelength=1.4,
              columnspacing=1.4)


# ─── Panel C — train.csv head-to-head ──────────────────────────────
def panel_C_train_hth(ax):
    tc = pd.read_csv(ROOT / "step5_experiments/results/26c_train_tool_comparison.csv")
    name_map = {"Framework (rule+LLM)": "OtoVCE"}
    tc.tool = tc.tool.replace(name_map)
    tc = tc.sort_values("AUC", ascending=True).reset_index(drop=True)

    y = np.arange(len(tc))
    colors = [PALETTE.get(t, "#94a3b8") for t in tc.tool]
    ax.barh(y, tc.AUC.values, color=colors, alpha=0.92,
            edgecolor="white", linewidth=0.6, height=0.62)
    for i, r in tc.iterrows():
        sens1 = r["Sens@FPR=1%"]
        ax.text(r.AUC + 0.004, i, f"{r.AUC:.4f}   |   sens@FPR=1% = {sens1}",
                va="center", fontsize=9, color="#1f2937")

    ax.set_yticks(y); ax.set_yticklabels(tc.tool, fontsize=10)
    ax.set_xlim(0.83, 1.10)
    ax.set_xlabel("AUC on PLM training cohort (PLM-derived rules disabled, N = 8,096)")
    ax.set_title("C    Memorization defense on the PLM training cohort", loc="left")


# ─── Panel D — Rule-only vs full pipeline on train.csv ─────────────
def panel_D_contribution(ax):
    df = pd.read_csv(ROOT / "step5_experiments/results/26b_story1_train_full_pipeline.csv")
    # Extract metrics
    auc_row = df[df.metric == "AUC"].iloc[0]
    auc_rule = float(auc_row.baseline_rule_only)
    auc_full = float(auc_row.full_pipeline)
    sens_row = df[df.metric == "Sens @ FPR=1%"].iloc[0]
    sens_full = float(sens_row.full_pipeline.rstrip("%"))
    # Per train summary, rule-only sens at framework's natural P/LP threshold = 67.05%
    sens_rule_thresh = 67.05  # from STORY.md (rule-only Sens @ P/LP threshold)
    sens_full_thresh = 72.49

    x = np.arange(2)
    width = 0.32
    auc_vals  = [auc_rule, auc_full]
    sens_vals = [sens_rule_thresh, sens_full_thresh]

    color_a = "#2F4858"
    color_b = OTOVCE

    bars1 = ax.bar(x - width/2, auc_vals, width=width,
                   color=color_a, alpha=0.92, edgecolor="white",
                   linewidth=0.6, label="AUC")
    ax.set_ylabel("AUC", color=color_a, fontsize=10)
    ax.tick_params(axis="y", labelcolor=color_a)
    ax.set_ylim(0.95, 1.005)
    for i, v in enumerate(auc_vals):
        ax.text(i - width/2, v + 0.0008, f"{v:.4f}", ha="center",
                fontsize=9, color=color_a, fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    bars2 = ax2.bar(x + width/2, sens_vals, width=width,
                    color=color_b, alpha=0.92, edgecolor="white",
                    linewidth=0.6, label="Sens at threshold (%)")
    ax2.set_ylabel("Sensitivity at P/LP threshold (%)", color=color_b, fontsize=10)
    ax2.tick_params(axis="y", labelcolor=color_b)
    ax2.set_ylim(60, 80)
    for i, v in enumerate(sens_vals):
        ax2.text(i + width/2, v + 0.4, f"{v:.1f}%", ha="center",
                 fontsize=9, color=color_b, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(
        ["Rule engine only", "+ LLM Tier-2 (full pipeline)"], fontsize=9.5)

    handles = [bars1, bars2]
    ax.legend(handles, ["AUC", "Sens at threshold (%)"], loc="upper left",
              fontsize=9, frameon=False)
    ax.set_title("D    Stage-by-stage contribution on the PLM training cohort", loc="left")


def main():
    fig = plt.figure(figsize=(15.5, 11.0))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.30,
                  left=0.07, right=0.95, top=0.94, bottom=0.07)

    panel_A_auc(fig.add_subplot(gs[0, 0]))
    panel_B_sens(fig.add_subplot(gs[0, 1]))
    panel_C_train_hth(fig.add_subplot(gs[1, 0]))
    panel_D_contribution(fig.add_subplot(gs[1, 1]))

    fig.savefig(OUT / "fig3.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig3.png", dpi=300, bbox_inches="tight")
    print(f"saved -> {OUT / 'fig3.pdf'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
