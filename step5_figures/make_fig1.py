"""Figure 1 — Framework architecture (icon-driven, minimal text).

Vertical schematic with hand-drawn matplotlib icons.
Stages 1, 2, 4 are quiet single icons.  Stage 3 is the protagonist:
expanded 3-zone panel (papers → brain → strength badges) showing what
the LLM evidence layer adds beyond rules.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (Arc, Circle, FancyArrowPatch, FancyBboxPatch,
                                Polygon, Rectangle, Wedge)

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "main"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from style import PALETTE, apply_style

apply_style()

OTOVCE = PALETTE["OtoVCE"]
S1 = "#2F4858"
S2 = "#436E4F"
S3 = "#BC6C25"
S4 = OTOVCE
GREY = "#9ca3af"


# ─── Icon primitives ────────────────────────────────────────────────
def draw_dna(ax, cx, cy, w, h, color):
    """Two intersecting sine helices."""
    t = np.linspace(0, 2 * np.pi, 80)
    x1 = cx + (w / 2) * 0.55 * np.sin(t * 1.8)
    x2 = cx - (w / 2) * 0.55 * np.sin(t * 1.8)
    yy = cy - h / 2 + (t / (2 * np.pi)) * h
    ax.plot(x1, yy, color=color, linewidth=1.8, solid_capstyle="round")
    ax.plot(x2, yy, color=color, linewidth=1.8, solid_capstyle="round")
    for k in range(0, len(t), 8):
        ax.plot([x1[k], x2[k]], [yy[k], yy[k]], color=color, linewidth=0.7, alpha=0.55)


def draw_database(ax, cx, cy, w, h, color):
    """Stacked cylinders — enrichment / data sources."""
    layers = 3
    layer_h = h / (layers + 0.4)
    for i in range(layers):
        y = cy - h / 2 + i * layer_h * 1.1
        # body
        ax.add_patch(Rectangle((cx - w / 2, y), w, layer_h, facecolor="white",
                               edgecolor=color, linewidth=1.4))
        # top ellipse
        ax.add_patch(mpatches.Ellipse((cx, y + layer_h), w, layer_h * 0.45,
                                       facecolor="white", edgecolor=color, linewidth=1.4))
        # bottom curve
        ax.plot([cx - w / 2, cx + w / 2], [y, y], color=color, linewidth=1.4)


def draw_clipboard(ax, cx, cy, w, h, color):
    """Clipboard with check lines."""
    # body
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                 boxstyle="round,pad=0.02,rounding_size=0.06",
                                 facecolor="white", edgecolor=color, linewidth=1.5))
    # clip at top
    ax.add_patch(FancyBboxPatch((cx - w * 0.18, cy + h / 2 - 0.04), w * 0.36, 0.16,
                                 boxstyle="round,pad=0.02,rounding_size=0.04",
                                 facecolor="white", edgecolor=color, linewidth=1.5))
    # check rows
    for i in range(3):
        y = cy + h * 0.25 - i * h * 0.2
        # checkbox
        ax.add_patch(Rectangle((cx - w * 0.30, y - 0.06), 0.13, 0.12,
                               facecolor="white", edgecolor=color, linewidth=1.0))
        # tick inside checkbox
        ax.plot([cx - w * 0.27, cx - w * 0.235, cx - w * 0.18],
                [y, y - 0.04, y + 0.05], color=color, linewidth=1.4,
                solid_capstyle="round")
        # rule line
        ax.plot([cx - w * 0.10, cx + w * 0.30], [y, y],
                color=color, linewidth=0.9, alpha=0.6)


def draw_paper_stack(ax, cx, cy, w, h, color, n=4):
    """Stack of journal pages, slightly fanned."""
    for i in range(n):
        off_x = (i - n / 2) * 0.10
        off_y = -i * 0.08
        page = Rectangle((cx - w / 2 + off_x, cy - h / 2 + off_y), w, h,
                         facecolor="white", edgecolor=color, linewidth=1.2)
        ax.add_patch(page)
        # top "title" line
        ax.plot([cx - w / 2 + off_x + 0.10, cx + w / 2 + off_x - 0.10],
                [cy + h / 2 + off_y - 0.18, cy + h / 2 + off_y - 0.18],
                color=color, linewidth=1.6)
        # body lines
        for j in range(3):
            yy = cy + h / 2 + off_y - 0.40 - j * 0.18
            ax.plot([cx - w / 2 + off_x + 0.10,
                     cx + w / 2 + off_x - 0.20 - (j == 2) * 0.15],
                    [yy, yy], color=color, linewidth=0.6, alpha=0.55)


def draw_brain(ax, cx, cy, r, color):
    """Stylized brain — central blob plus dotted nodes."""
    # main lobes (two overlapping circles)
    ax.add_patch(Circle((cx - r * 0.25, cy), r * 0.85,
                        facecolor="white", edgecolor=color, linewidth=1.6))
    ax.add_patch(Circle((cx + r * 0.25, cy), r * 0.85,
                        facecolor="white", edgecolor=color, linewidth=1.6))
    # central seam
    ax.plot([cx, cx], [cy - r * 0.7, cy + r * 0.7],
            color=color, linewidth=0.9, alpha=0.6)
    # cortex squiggles
    rng = np.random.default_rng(7)
    for _ in range(7):
        x0 = cx + rng.uniform(-r * 0.85, r * 0.85)
        y0 = cy + rng.uniform(-r * 0.55, r * 0.55)
        size = rng.uniform(0.05, 0.18)
        ax.add_patch(Arc((x0, y0), size, size,
                         theta1=0, theta2=180,
                         color=color, linewidth=0.9, alpha=0.55))
    # neural network overlay — small dots + connecting lines
    nodes = [(cx + r * np.cos(a), cy + r * np.sin(a))
             for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    for nx, ny in nodes:
        ax.add_patch(Circle((nx, ny), 0.06, facecolor=color,
                            edgecolor="white", linewidth=0.6, zorder=3))
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            ax.plot([nodes[i][0], nodes[j][0]],
                    [nodes[i][1], nodes[j][1]],
                    color=color, linewidth=0.4, alpha=0.30, zorder=2)


def draw_strength_badge(ax, cx, cy, w, h, label, color):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                 boxstyle="round,pad=0.02,rounding_size=0.10",
                                 facecolor=color, edgecolor=color, linewidth=1.0))
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=10, fontweight="bold", color="white")
    # PMID link icon
    ax.add_patch(FancyBboxPatch((cx + w / 2 + 0.05, cy - 0.10), 0.18, 0.20,
                                 boxstyle="round,pad=0.02,rounding_size=0.04",
                                 facecolor="white", edgecolor=color, linewidth=0.9))
    ax.plot([cx + w / 2 + 0.10, cx + w / 2 + 0.20],
            [cy + 0.02, cy + 0.02],
            color=color, linewidth=1.0)


def draw_dial(ax, cx, cy, r, color, p=0.90):
    """Half-circle probability gauge."""
    # filled background regions B / VUS / P
    Wedge((cx, cy), r, 180, 130, lw=0)
    ax.add_patch(Wedge((cx, cy), r, 130, 180, facecolor="#dbeafe", edgecolor="none"))
    ax.add_patch(Wedge((cx, cy), r, 50, 130, facecolor="#fef3c7", edgecolor="none"))
    ax.add_patch(Wedge((cx, cy), r, 0, 50, facecolor="#fecaca", edgecolor="none"))
    # outer arc
    ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=0, theta2=180,
                     color=color, linewidth=1.6))
    # base line
    ax.plot([cx - r, cx + r], [cy, cy], color=color, linewidth=1.0)
    # needle at p
    angle = np.pi * (1 - p)
    nx = cx + r * 0.85 * np.cos(angle)
    ny = cy + r * 0.85 * np.sin(angle)
    ax.add_patch(FancyArrowPatch((cx, cy), (nx, ny),
                                  arrowstyle="-|>", mutation_scale=14,
                                  color=color, linewidth=2.2))
    ax.add_patch(Circle((cx, cy), 0.06, facecolor=color, edgecolor="white",
                        linewidth=1.0, zorder=4))
    # endpoints
    ax.text(cx - r - 0.05, cy - 0.18, "B", fontsize=10, fontweight="bold",
            color="#1e3a8a", ha="center")
    ax.text(cx + r + 0.05, cy - 0.18, "P", fontsize=10, fontweight="bold",
            color=OTOVCE, ha="center")


def draw_report(ax, cx, cy, w, h, color):
    """Document with a check seal."""
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                 boxstyle="round,pad=0.02,rounding_size=0.05",
                                 facecolor="white", edgecolor=color, linewidth=1.5))
    # header line
    ax.plot([cx - w * 0.30, cx + w * 0.10],
            [cy + h * 0.30, cy + h * 0.30],
            color=color, linewidth=1.6)
    # body lines
    for i in range(3):
        yy = cy + h * 0.05 - i * 0.13
        ax.plot([cx - w * 0.30, cx + w * 0.20], [yy, yy],
                color=color, linewidth=0.7, alpha=0.6)
    # seal
    ax.add_patch(Circle((cx + w * 0.30, cy - h * 0.20), 0.16,
                        facecolor=color, edgecolor=color, linewidth=0))
    ax.plot([cx + w * 0.24, cx + w * 0.29, cx + w * 0.36],
            [cy - h * 0.20, cy - h * 0.25, cy - h * 0.16],
            color="white", linewidth=1.6, solid_capstyle="round")


# ─── Layout ─────────────────────────────────────────────────────────
def panel_pipeline(ax):
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 22)
    ax.axis("off")

    cx_main = 6.0

    # ── 1 · Variant input ──
    y_in = 21.0
    draw_dna(ax, cx_main, y_in, 1.2, 1.4, S1)
    ax.text(cx_main, y_in - 1.05, "Missense variant",
            ha="center", va="top", fontsize=10, color="#1f2937")

    _arrow(ax, y_in - 1.45, y_in - 1.85, cx_main)

    # ── 2 · Stage 1 — Enrichment ──
    y1 = 18.45
    draw_database(ax, cx_main, y1, 1.4, 1.2, S1)
    ax.text(cx_main, y1 - 1.05, "1.  Enrichment", ha="center", va="top",
            fontsize=11, fontweight="bold", color=S1)

    _arrow(ax, y1 - 1.40, y1 - 1.80, cx_main)

    # ── 3 · Stage 2 — Rule engine ──
    y2 = 16.0
    draw_clipboard(ax, cx_main, y2, 1.4, 1.4, S2)
    ax.text(cx_main, y2 - 1.05, "2.  Rule engine", ha="center", va="top",
            fontsize=11, fontweight="bold", color=S2)

    _arrow(ax, y2 - 1.40, y2 - 1.85, cx_main)
    ax.text(cx_main + 0.25, y2 - 1.62, "if VUS",
            ha="left", va="center", fontsize=8.5, color="#6b7280", style="italic")

    # ── 4 · Stage 3 — LLM evidence (EXPANDED) ──
    y3_top = 13.65
    y3_bot = 8.05
    panel_x = 0.7
    panel_w = 10.6
    panel_h = y3_top - y3_bot
    panel = FancyBboxPatch((panel_x, y3_bot), panel_w, panel_h,
                            boxstyle="round,pad=0.06,rounding_size=0.22",
                            facecolor="#F4EBD9", edgecolor=S3, linewidth=2.4)
    ax.add_patch(panel)
    ax.text(cx_main, y3_top - 0.40, "3.  LLM evidence",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=S3)

    # Three internal zones: papers (left) → brain (middle) → badges (right)
    zone_y = y3_bot + (panel_h - 0.5) / 2

    # Zone A — paper stack (literature retrieval)
    draw_paper_stack(ax, panel_x + 1.40, zone_y - 0.20, 1.30, 1.55, S3, n=4)

    # Zone B — brain (LLM reading with mech-aware context)
    brain_cx = cx_main
    brain_cy = zone_y - 0.20
    draw_brain(ax, brain_cx, brain_cy, 1.05, S3)

    # Zone C — three strength badges with PMID link icon + audit checkmark
    badge_x = panel_x + panel_w - 1.55
    badge_w = 1.05
    badge_h = 0.55
    for k, lab in enumerate(["PS3", "BS3", "PS4"]):
        by = zone_y + 0.55 - k * 0.75
        draw_strength_badge(ax, badge_x, by, badge_w, badge_h, lab, S3)
    # audit check
    ax.add_patch(Circle((badge_x + 1.0, zone_y - 1.50), 0.18,
                        facecolor="#16a34a", edgecolor="#16a34a", linewidth=0))
    ax.plot([badge_x + 0.93, badge_x + 0.99, badge_x + 1.10],
            [zone_y - 1.50, zone_y - 1.55, zone_y - 1.43],
            color="white", linewidth=1.5, solid_capstyle="round")
    ax.text(badge_x + 0.50, zone_y - 1.50, "audit",
            ha="right", va="center", fontsize=8.5, color="#16a34a",
            fontweight="bold")

    # Internal arrows: papers → brain, brain → badges
    ax.add_patch(FancyArrowPatch(
        (panel_x + 2.20, brain_cy), (brain_cx - 1.20, brain_cy),
        arrowstyle="-|>", mutation_scale=14, color=S3, linewidth=1.4))
    ax.add_patch(FancyArrowPatch(
        (brain_cx + 1.20, brain_cy), (badge_x - 0.65, brain_cy),
        arrowstyle="-|>", mutation_scale=14, color=S3, linewidth=1.4))

    # Mech-aware context — small label arrow into the brain
    ax.add_patch(FancyArrowPatch(
        (brain_cx, brain_cy + 1.55), (brain_cx, brain_cy + 1.05),
        arrowstyle="-|>", mutation_scale=10, color=S3,
        linewidth=1.0, linestyle=(0, (3, 2))))
    ax.text(brain_cx + 0.10, brain_cy + 1.45, "PLM mechanism",
            ha="left", va="center", fontsize=8, color=S3, style="italic")

    _arrow(ax, y3_bot, y3_bot - 0.45, cx_main)

    # ── 5 · Stage 4 — Aggregation ──
    y4 = 6.40
    draw_dial(ax, cx_main, y4, 0.95, S4, p=0.90)
    ax.text(cx_main, y4 - 1.20, "4.  Aggregation",
            ha="center", va="top", fontsize=11, fontweight="bold", color=S4)

    _arrow(ax, y4 - 1.55, y4 - 2.00, cx_main)

    # ── 6 · Output ──
    y_out = 3.7
    draw_report(ax, cx_main, y_out, 1.5, 1.2, S4)
    ax.text(cx_main, y_out - 0.95, "Classified variant",
            ha="center", va="top", fontsize=10, color="#1f2937")

    # ── Side bypass ──
    bx = panel_x + panel_w + 0.20
    ax.plot([bx, bx], [y2, y4], color=GREY, linewidth=1.0,
            linestyle=(0, (4, 3)))
    ax.plot([cx_main + 0.85, bx], [y2, y2], color=GREY, linewidth=1.0,
            linestyle=(0, (4, 3)))
    ax.add_patch(FancyArrowPatch(
        (bx, y4), (cx_main + 0.95, y4),
        arrowstyle="-|>", mutation_scale=12, color=GREY,
        linewidth=1.0, linestyle=(0, (4, 3))))
    ax.text(bx + 0.05, (y2 + y4) / 2, "rule-confident\nbypass",
            ha="left", va="center", fontsize=8.5, color=GREY,
            style="italic", linespacing=1.4)


def _arrow(ax, y_top, y_bot, x_mid, color=GREY, lw=1.4):
    ax.add_patch(FancyArrowPatch((x_mid, y_top), (x_mid, y_bot),
                                  arrowstyle="-|>", mutation_scale=18,
                                  color=color, linewidth=lw))


def main():
    fig, ax = plt.subplots(figsize=(8.5, 13.0))
    panel_pipeline(ax)
    ax.set_title("Figure 1.    Framework architecture", loc="left",
                 fontsize=12.5, fontweight="bold", pad=12)
    fig.savefig(OUT / "fig1.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig1.png", dpi=300, bbox_inches="tight")
    print(f"saved -> {OUT / 'fig1.pdf'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
