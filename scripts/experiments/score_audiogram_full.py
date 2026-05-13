"""Validate PLM dB-gain head against expanded audiogram cohort:
Snoeckx 2005 multicenter GJB2 cohort + literature severity for non-GJB2
variants from 30-case POC.

Pool PLM predictions across all data splits for max coverage.
"""
import json
import re
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

PLM_FILES = [
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_V1_otof.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_V2_temporal.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_V3_dvd_full.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_V3_dvd_strong.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_train.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_vus_pool.csv',
]


def parse_aa(short_pc: str) -> str:
    aa_map = {
        'A': 'Ala', 'R': 'Arg', 'N': 'Asn', 'D': 'Asp', 'C': 'Cys',
        'E': 'Glu', 'Q': 'Gln', 'G': 'Gly', 'H': 'His', 'I': 'Ile',
        'L': 'Leu', 'K': 'Lys', 'M': 'Met', 'F': 'Phe', 'P': 'Pro',
        'S': 'Ser', 'T': 'Thr', 'W': 'Trp', 'Y': 'Tyr', 'V': 'Val',
    }
    m = re.match(r"([A-Z])(\d+)([A-Z])$", short_pc)
    if not m: return short_pc
    return f"{aa_map[m.group(1)]}{m.group(2)}{aa_map[m.group(3)]}"


def plm_dbgain_to_ordinal(z: float) -> int:
    if z > 0.3: return 1
    if z > 0.0: return 2
    if z > -0.3: return 3
    return 4


def main():
    # Load Snoeckx GJB2 cohort
    gjb2 = json.loads(Path("/tmp/snoeckx_gjb2_per_variant_severity.json").read_text())
    print(f"Snoeckx 2005 GJB2 entries: {len(gjb2['variants'])}")

    # Aggregate: take median ordinal per variant (some variants appear multiple times in different trans contexts)
    by_variant = defaultdict(list)
    for v in gjb2['variants']:
        if 'severity_ordinal' in v and isinstance(v['severity_ordinal'], int):
            by_variant[v['variant']].append({
                'pta': v.get('median_pta'),
                'ord': v['severity_ordinal'],
                'context': v.get('trans_with') or 'homozygous' if v.get('homozygous') else 'unknown',
                'n': v.get('n', 1),
            })
    print(f"Unique GJB2 variants: {len(by_variant)}")

    # Load literature cohort from earlier
    lit_extra = json.loads(Path("/tmp/published_audiogram_cohort.json").read_text())

    # Pool PLM predictions
    dfs = []
    for f in PLM_FILES:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except: pass
    plm = pd.concat(dfs, ignore_index=True).drop_duplicates(['gene','protein_change'])
    plm_idx = plm.set_index(['gene', 'protein_change'])
    print(f"Total PLM predictions: {len(plm)}\n")

    # Score
    rows = []
    for variant, contexts in by_variant.items():
        # Pool: take weighted-average ordinal across contexts (weight by n patients)
        total_n = sum(c['n'] for c in contexts)
        avg_ord = sum(c['ord'] * c['n'] for c in contexts) / total_n
        median_pta = np.median([c['pta'] for c in contexts])
        pc_three = parse_aa(variant)
        if pc_three == variant: continue
        try:
            er = plm_idx.loc[("GJB2", pc_three)]
        except KeyError:
            continue
        if isinstance(er, pd.DataFrame): er = er.iloc[0]
        plm_db = er.plm_dbgain_pred
        plm_pb = er.plm_pred_pb
        plm_ord = plm_dbgain_to_ordinal(plm_db)
        rows.append({
            'gene': 'GJB2', 'variant': variant,
            'lit_severity_ord': round(avg_ord, 1),
            'lit_pta_med': median_pta,
            'plm_db': round(plm_db, 3),
            'plm_pb': round(plm_pb, 3),
            'plm_ord': plm_ord,
            'n_patients': total_n,
            'source': 'Snoeckx2005_PMID16380907',
            'lit_severity_ord_int': int(round(avg_ord)),
        })

    # Add non-GJB2 from earlier list
    for v in lit_extra:
        gene = v['gene']
        if gene == "GJB2": continue
        pc = v['variant']
        pc_three = parse_aa(pc) if re.match(r"^[A-Z]\d+[A-Z]$", pc) else pc
        try:
            er = plm_idx.loc[(gene, pc_three)]
        except KeyError:
            continue
        if isinstance(er, pd.DataFrame): er = er.iloc[0]
        plm_db = er.plm_dbgain_pred
        s = v.get('severity', '').lower()
        if 'mild' in s and 'late' not in s and 'moderate' not in s: ord_lit = 1
        elif 'mild late-onset' in s or 'late-onset' in s: ord_lit = 1
        elif 'low-frequency' in s: ord_lit = 1
        elif 'moderate-severe' in s: ord_lit = 3
        elif 'moderate' in s and 'severe' not in s: ord_lit = 2
        elif 'severe-profound' in s: ord_lit = 4
        elif 'severe' in s and 'profound' not in s: ord_lit = 3
        elif 'profound' in s: ord_lit = 4
        else: continue
        plm_ord = plm_dbgain_to_ordinal(plm_db)
        rows.append({
            'gene': gene, 'variant': pc,
            'lit_severity_ord': ord_lit,
            'lit_pta_med': None,
            'plm_db': round(plm_db, 3),
            'plm_pb': round(er.plm_pred_pb, 3),
            'plm_ord': plm_ord,
            'n_patients': 1,
            'source': v.get('source_pmid','literature'),
            'lit_severity_ord_int': ord_lit,
        })

    df = pd.DataFrame(rows)
    print(f"Audiogram severity validation set: N = {len(df)} variants")
    print(f"  GJB2: {(df.gene == 'GJB2').sum()}")
    print(f"  Non-GJB2: {(df.gene != 'GJB2').sum()}")
    print()

    # Spearman correlation (ordinal vs ordinal)
    try:
        from scipy.stats import spearmanr
        rho, p = spearmanr(df.lit_severity_ord_int, df.plm_ord)
        print(f"Spearman ρ (lit ordinal vs PLM ordinal): {rho:.3f} (p={p:.3e}, N={len(df)})")
    except ImportError:
        rho = df.lit_severity_ord_int.corr(df.plm_ord, method='spearman')
        print(f"Spearman ρ: {rho:.3f}")

    # Pearson on raw PTA vs PLM dB-gain (where PTA available)
    df_pta = df[df.lit_pta_med.notna()].copy()
    if len(df_pta) >= 5:
        try:
            from scipy.stats import pearsonr
            r_pearson, p_pearson = pearsonr(df_pta.lit_pta_med, df_pta.plm_db)
            print(f"Pearson r (lit PTA dB vs PLM dB-gain z-score): {r_pearson:.3f} (p={p_pearson:.3e}, N={len(df_pta)})")
        except: pass

    # Confusion matrix
    print("\n=== Severity ordinal confusion matrix ===")
    cm = pd.crosstab(df.lit_severity_ord_int, df.plm_ord, margins=True)
    print(cm)

    print(f"\nMean |severity diff| (ordinal): {(df.lit_severity_ord_int - df.plm_ord).abs().mean():.2f}")
    print(f"  Exact match: {((df.lit_severity_ord_int - df.plm_ord).abs() == 0).sum()}/{len(df)} = {100*((df.lit_severity_ord_int - df.plm_ord).abs() == 0).sum()/len(df):.0f}%")
    print(f"  Off by 1:    {((df.lit_severity_ord_int - df.plm_ord).abs() == 1).sum()}/{len(df)} = {100*((df.lit_severity_ord_int - df.plm_ord).abs() == 1).sum()/len(df):.0f}%")
    print(f"  Off by 2+:   {((df.lit_severity_ord_int - df.plm_ord).abs() >= 2).sum()}/{len(df)} = {100*((df.lit_severity_ord_int - df.plm_ord).abs() >= 2).sum()/len(df):.0f}%")

    df.to_csv("/tmp/audiogram_severity_full.csv", index=False)
    print(f"\nSaved /tmp/audiogram_severity_full.csv")


if __name__ == "__main__":
    main()
