"""Shared style + coordinated palette for paper figures.

Editorial / Nature-Cell style:
  • Framework = signature deep wine red
  • Baselines = muted, less saturated; warm + cool balanced
  • Raw LLMs = neutral pastels
  • Direction (FP / FN) = warm vs cool
  • Splits = consistent across figures
"""

import matplotlib.pyplot as plt

# ─── Single source of truth ────────────────────────────────────────────
FRAMEWORK = "#8B2635"       # wine, signature protagonist
OTOVCE = FRAMEWORK          # legacy alias

PALETTE = {
    "OtoVCE":         FRAMEWORK,   # primary display name
    "Framework":      FRAMEWORK,   # alias
    "HL-PLM":         "#2F4858",   # charcoal-navy (closest competitor)
    "REVEL":          "#BC6C25",   # ochre
    "AlphaMissense":  "#436E4F",   # forest green
    "EVE":            "#6B8EAE",   # dusty blue
    "ESM1b":          "#7C5A8C",   # dusty violet
    "PrimateAI":      "#A89B8C",   # taupe
    "CADD":           "#B98D5F",   # tan
    "InterVar":       "#999999",   # neutral gray
    # Raw-LLM cohort (visually grouped, lighter)
    "DeepSeek (raw)": "#B7A8C9",   # pale violet
    "Claude (raw)":   "#D4A8B5",   # pale rose
    # Mech-aware A/B
    "Mech-aware":     "#C28B3A",   # warm gold
    "Generic":        "#9CA3AB",   # cool slate
    # Direction
    "y=0→Path (FP)":  "#A03939",
    "y=1→Benign (FN)":"#2C5282",
    # Splits — consistent ramp
    "val_temporal":   "#2F4858",
    "val_holdgene":   "#436E4F",
    "val_dvd_strong": "#BC6C25",
    "train":          FRAMEWORK,
}

# ─── Figure-wide rcParams ──────────────────────────────────────────────
def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelweight": "normal",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#4b5563",
        "axes.labelcolor": "#1f2937",
        "axes.titlecolor": "#1f2937",
        "axes.facecolor": "#ffffff",
        "figure.facecolor": "#ffffff",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": "#4b5563",
        "ytick.color": "#4b5563",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.linestyle": "-",
        "grid.alpha": 0.18,
        "grid.linewidth": 0.5,
        "grid.color": "#9ca3af",
        "axes.axisbelow": True,
    })
