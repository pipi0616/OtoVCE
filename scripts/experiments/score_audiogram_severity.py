"""Validate PLM dB-gain head against published audiogram cohort.

Severity tiers (literature-based) → mapped to ordinal scale:
  mild = 25-40 dB         → ordinal 1
  moderate = 41-55 dB     → ordinal 2
  severe = 56-90 dB       → ordinal 3
  profound = >90 dB       → ordinal 4

PLM dB-gain z-score → ordinal via thresholds:
  >0.3 → mild (1)
  0.0 to 0.3 → moderate (2)
  -0.3 to 0.0 → severe (3)
  <-0.3 → profound (4)

Quantify: Spearman correlation between literature severity ordinal and
PLM-predicted ordinal.
"""
from __future__ import annotations
import json
from pathlib import Path
import re

import pandas as pd
import numpy as np

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")


def parse_severity_to_ordinal(severity: str) -> int | None:
    """Map a severity string to ordinal 1-4."""
    s = severity.lower()
    if "mild" in s and "late" not in s and "moderate" not in s:
        return 1
    if "low-frequency" in s:
        return 1  # low-frequency progressive often mild-moderate
    if "mild late-onset" in s or "late-onset" in s:
        return 1
    if "moderate" in s and "severe" not in s:
        return 2
    if "moderate-severe" in s:
        return 3
    if "severe" in s and "profound" not in s:
        return 3
    if "severe-profound" in s:
        return 4
    if "profound" in s:
        return 4
    if "variable" in s:
        return None  # cannot map
    return None


def parse_aa(short_pc: str) -> str:
    aa_map = {
        'A': 'Ala', 'R': 'Arg', 'N': 'Asn', 'D': 'Asp', 'C': 'Cys',
        'E': 'Glu', 'Q': 'Gln', 'G': 'Gly', 'H': 'His', 'I': 'Ile',
        'L': 'Leu', 'K': 'Lys', 'M': 'Met', 'F': 'Phe', 'P': 'Pro',
        'S': 'Ser', 'T': 'Thr', 'W': 'Trp', 'Y': 'Tyr', 'V': 'Val',
    }
    if not short_pc or short_pc[0] not in aa_map:
        return short_pc
    m = re.match(r"([A-Z])(\d+)([A-Z])(?:Ter|fs|del)?$", short_pc)
    if not m:
        # Try Met1 and Ter
        m2 = re.match(r"([A-Z])(\d+)Ter$", short_pc)
        if m2:
            return f"{aa_map[m2.group(1)]}{m2.group(2)}Ter"
        return short_pc
    return f"{aa_map[m.group(1)]}{m.group(2)}{aa_map[m.group(3)]}"


def plm_dbgain_to_ordinal(z: float) -> int:
    if z > 0.3: return 1
    if z > 0.0: return 2
    if z > -0.3: return 3
    return 4


def main():
    cohort = json.loads(Path("/tmp/published_audiogram_cohort.json").read_text())
    en = pd.read_parquet(
        CACHE / "enriched_val_temporal_extended_with_hhl_and_clean_predictors.parquet"
    )

    # Also check val_holdgene_otof and val_dvd_strong
    en2 = pd.read_parquet(
        CACHE / "enriched_val_holdgene_otof_with_hhl_and_clean_predictors.parquet"
    )
    en3 = pd.read_parquet(
        CACHE / "enriched_val_dvd_strong_with_hhl_and_clean_predictors.parquet"
    )
    all_en = pd.concat([en, en2, en3], ignore_index=True).drop_duplicates(['gene','protein_change'])

    rows = []
    for c in cohort:
        gene = c["gene"]
        # Translate variant to three-letter
        vstr = c["variant"]
        pc_three = parse_aa(vstr)
        if pc_three == vstr:  # not parseable
            continue
        match = all_en[(all_en.gene == gene) & (all_en.protein_change == pc_three)]
        if len(match) == 0:
            continue
        m = match.iloc[0]
        plm_db = m.get("plm_dbgain_pred")
        plm_pb = m.get("plm_pred_pb")
        if pd.isna(plm_db):
            continue

        lit_ord = parse_severity_to_ordinal(c.get("severity", ""))
        if lit_ord is None:
            continue
        plm_ord = plm_dbgain_to_ordinal(plm_db)

        rows.append({
            "gene": gene, "variant": vstr,
            "lit_severity": c["severity"],
            "lit_ordinal": lit_ord,
            "plm_dbgain": round(plm_db, 3),
            "plm_pb": round(plm_pb, 3),
            "plm_ordinal": plm_ord,
            "abs_diff": abs(plm_ord - lit_ord),
            "pmid": c.get("source_pmid"),
        })

    df = pd.DataFrame(rows)
    print(f"Audiogram cohort variants matched in our data: {len(df)}/{len(cohort)}")
    print()
    print(df.to_string())

    # Spearman correlation
    if len(df) >= 4:
        try:
            from scipy.stats import spearmanr
            rho, p = spearmanr(df.lit_ordinal, df.plm_ordinal)
            print(f"\nSpearman rho between PLM dB-gain ordinal and literature severity ordinal: {rho:.3f} (p={p:.3e})")
        except ImportError:
            ranks_l = df.lit_ordinal.rank()
            ranks_p = df.plm_ordinal.rank()
            rho = ranks_l.corr(ranks_p)
            print(f"\nSpearman rho: {rho:.3f}")

    print(f"\nMean |severity diff| (ordinal): {df.abs_diff.mean():.2f}")
    print(f"  Exact match: {(df.abs_diff == 0).sum()}/{len(df)} = {100*(df.abs_diff == 0).sum()/len(df):.0f}%")
    print(f"  Off by 1:    {(df.abs_diff == 1).sum()}/{len(df)} = {100*(df.abs_diff == 1).sum()/len(df):.0f}%")
    print(f"  Off by 2+:   {(df.abs_diff >= 2).sum()}/{len(df)} = {100*(df.abs_diff >= 2).sum()/len(df):.0f}%")

    df.to_csv("/tmp/audiogram_severity_validation.csv", index=False)


if __name__ == "__main__":
    main()
