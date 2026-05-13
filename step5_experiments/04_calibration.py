"""step5_experiments/04_calibration.py — Pejaver-style reliability diagram.

Plots predicted p_post_step3 vs observed pathogenicity rate. A perfectly
calibrated model lies on the diagonal. Brier score and ECE are reported.

OUTPUT:
  step5_experiments/results/04_calibration.csv (per-bin counts)
  step5_experiments/results/04_calibration.md
  step5_experiments/results/04_calibration.pdf / .png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def calibration_curve(y, p, n_bins: int = 10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.digitize(p, bins[:-1], right=False) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        n = mask.sum()
        if n == 0:
            continue
        bin_lo, bin_hi = bins[b], bins[b + 1]
        mean_p = p[mask].mean()
        observed = y[mask].mean()
        rows.append({"bin_lo": bin_lo, "bin_hi": bin_hi,
                     "n": int(n), "mean_predicted_p": mean_p,
                     "observed_path_rate": observed})
    return pd.DataFrame(rows)


def ece(df_cal: pd.DataFrame) -> float:
    """Expected Calibration Error."""
    total = df_cal.n.sum()
    return float((df_cal.n / total *
                  (df_cal.mean_predicted_p - df_cal.observed_path_rate).abs()).sum())


def main():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    all_rows = []
    for ax, split in zip(axes,
                         ["val_temporal_extended","val_holdgene_otof","val_dvd_strong"]):
        df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        df = df[df.y.notna()]
        y = df.y.astype(int).values
        p = df.p_post_step3.values
        cal = calibration_curve(y, p, n_bins=10)
        cal["split"] = split
        all_rows.append(cal)
        bs = brier_score_loss(y, p)
        e = ece(cal)
        ax.plot([0, 1], [0, 1], "--", color="#bbbbbb", lw=1, label="perfect")
        ax.plot(cal.mean_predicted_p, cal.observed_path_rate,
                "o-", color="#d62728", lw=2, markersize=7,
                label=f"Framework v3")
        for _, r in cal.iterrows():
            ax.annotate(f"n={r.n}",
                        (r.mean_predicted_p, r.observed_path_rate),
                        textcoords="offset points", xytext=(5, -10), fontsize=7)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted p_post_step3")
        ax.set_ylabel("Observed pathogenicity rate")
        ax.set_title(f"{split}\nBrier={bs:.4f}, ECE={e:.4f}", fontsize=10)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Reliability diagram — Tavtigian Bayesian sigmoid posterior", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "04_calibration.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "04_calibration.png", dpi=200, bbox_inches="tight")

    cal_all = pd.concat(all_rows, ignore_index=True)
    cal_all.to_csv(OUT / "04_calibration.csv", index=False)

    with open(OUT / "04_calibration.md", "w") as f:
        f.write("# Calibration of p_post_step3 (Tavtigian Bayesian posterior)\n\n")
        for s, g in cal_all.groupby("split"):
            df_full = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{s}.csv")
            df_full = df_full[df_full.y.notna()]
            y = df_full.y.astype(int).values
            p = df_full.p_post_step3.values
            bs = brier_score_loss(y, p)
            e = ece(g)
            f.write(f"## {s}\n\n")
            f.write(f"- Brier score: **{bs:.4f}** (lower is better)\n")
            f.write(f"- Expected Calibration Error: **{e:.4f}**\n\n")
            f.write("| Bin (p_post) | N | Mean predicted | Observed path rate |\n")
            f.write("|---|:-:|:-:|:-:|\n")
            for _, r in g.iterrows():
                f.write(f"| [{r.bin_lo:.1f}, {r.bin_hi:.1f}) | {r.n} | "
                        f"{r.mean_predicted_p:.3f} | {r.observed_path_rate:.3f} |\n")
            f.write("\n")

    print(f"Wrote {OUT/'04_calibration.csv'}")
    print(f"Wrote {OUT/'04_calibration.md'}")
    print(f"Wrote {OUT/'04_calibration.pdf'} / .png")


if __name__ == "__main__":
    main()
