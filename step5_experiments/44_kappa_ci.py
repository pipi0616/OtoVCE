"""Experiment 44 — Confidence interval for the ClinGen-VCEP concordance
Cohen's kappa (Reviewer 3, C4). Bootstrap 95% CI on kappa (N=50 unique
expert-curated variants) + Wilson 95% CI on the direction-agreement rate.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

RES = Path(__file__).resolve().parents[1] / "step5_experiments/results"
df = pd.read_csv(RES / "31_chapter_K_clingen_vcep.csv").drop_duplicates(
    ["gene", "protein_change"]).reset_index(drop=True)
e = df["expert_3"].values
f = df["framework_3"].values
n = len(df)

kappa = cohen_kappa_score(e, f)
agree = (e == f).sum()

rng = np.random.default_rng(42)
boots = []
for _ in range(10000):
    idx = rng.integers(0, n, n)
    ee, ff = e[idx], f[idx]
    if len(set(ee)) < 2 or len(set(ff)) < 2:
        continue
    boots.append(cohen_kappa_score(ee, ff))
klo, khi = np.percentile(boots, [2.5, 97.5])

# Wilson CI for direction-agreement proportion
alo, ahi = proportion_confint(agree, n, alpha=0.05, method="wilson")

lines = [
    "# ClinGen-VCEP concordance — confidence intervals (Exp 44)",
    "",
    f"N = {n} unique expert-curated variants.",
    "",
    f"- **Cohen's κ = {kappa:.2f} (95 % CI {klo:.2f}–{khi:.2f})**, bootstrap, 10 000 resamples.",
    f"- **Direction agreement = {agree}/{n} = {agree/n*100:.0f} % (95 % CI {alo*100:.0f}–{ahi*100:.0f} %)**, Wilson.",
    "",
    "The point estimate κ = 0.57 sits in the 'moderate' agreement band "
    "(Landis & Koch 1977). As the reviewer notes, N = 50 is the number of "
    "hearing-loss variants curated by the ClinGen HL-VCEP at the time of "
    "analysis, so the interval is correspondingly wide; the point estimate "
    "and the 76 % direction-agreement rate are the primary summaries.",
]
(RES / "44_kappa_ci.md").write_text("\n".join(lines))
print("\n".join(lines))
