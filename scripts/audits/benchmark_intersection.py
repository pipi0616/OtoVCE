"""Fair head-to-head comparison on the INTERSECTION of variants where
all single-classifier scores are available (REVEL, AlphaMissense, EVE,
ESM1b, PrimateAI, CADD, HHL PLM).

This addresses the reviewer-level concern that earlier per-classifier
comparisons used different N (driven by missing predictor scores).
On the intersection, all methods are evaluated on identical variants.
"""
import math
from pathlib import Path
import pandas as pd
import numpy as np

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")


def wilson(k, n, z=1.96):
    if n == 0: return (0,0)
    p = k/n
    den = 1 + z*z/n
    cen = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return max(0,cen-half), min(1,cen+half)


def auc(scores, y):
    valid = scores.notna()
    s = scores[valid].values
    yy = y[valid].values
    pos = s[yy == 1]; neg = s[yy == 0]
    if len(pos) == 0 or len(neg) == 0: return float('nan')
    n_pos, n_neg = len(pos), len(neg)
    all_s = np.concatenate([pos, neg])
    ranks = pd.Series(all_s).rank().values
    return (ranks[:n_pos].sum() - n_pos*(n_pos+1)/2) / (n_pos*n_neg)


def threshold_metrics(df, score_col, p_thresh, b_thresh, label, lower_is_pathogenic=False):
    sub = df[df[score_col].notna()].copy()
    if lower_is_pathogenic:
        sub['call'] = 'VUS'
        sub.loc[sub[score_col] <= p_thresh, 'call'] = 'P'
        sub.loc[sub[score_col] >= b_thresh, 'call'] = 'B'
    else:
        sub['call'] = 'VUS'
        sub.loc[sub[score_col] >= p_thresh, 'call'] = 'P'
        sub.loc[sub[score_col] <= b_thresh, 'call'] = 'B'
    y1 = sub._y == 1
    y0 = sub._y == 0
    sens = int(((sub.call == 'P') & y1).sum())
    fp = int(((sub.call == 'P') & y0).sum())
    fn = int(((sub.call == 'B') & y1).sum())
    sens_lo, sens_hi = wilson(sens, int(y1.sum()))
    fp_lo, fp_hi = wilson(fp, int(y0.sum()))
    return {
        'method': label,
        'N': len(sub),
        'sens': f"{sens}/{int(y1.sum())} = {100*sens/max(1,int(y1.sum())):.1f}%",
        'sens_ci': f"[{100*sens_lo:.1f}%, {100*sens_hi:.1f}%]",
        'fp': f"{fp}/{int(y0.sum())} = {100*fp/max(1,int(y0.sum())):.2f}%",
        'fp_ci': f"[{100*fp_lo:.2f}%, {100*fp_hi:.2f}%]",
        'fn': f"{fn}/{int(y1.sum())} = {100*fn/max(1,int(y1.sum())):.2f}%",
    }


def main():
    en = pd.read_parquet(CACHE / "enriched_val_temporal_extended_with_hhl_and_clean_predictors.parquet")
    v3 = pd.read_parquet(CACHE / "agent_run_val_temporal_extended_1885_llm_lit_v2_v3_pp3_active.parquet")
    y_lookup = {(r['gene'], r['protein_change']): r['y'] for _, r in v3.iterrows()}
    cls_lookup = {(r['gene'], r['protein_change']): r['cls_with_pp3_with_llm'] for _, r in v3.iterrows()}
    en['_y'] = en.apply(lambda r: y_lookup.get((r['gene'], r['protein_change']), -1), axis=1)
    en['fw_cls'] = en.apply(lambda r: cls_lookup.get((r['gene'], r['protein_change']), '?'), axis=1)
    en = en[en._y.isin([0,1])]

    # Drop EVE (low coverage 46%); use 6 full-coverage classifiers
    classifier_cols = ['final_revel', 'final_am_score',
                        'mv_esm1b_rank', 'mv_primateai_score', 'final_cadd',
                        'plm_pred_pb']
    mask = en[classifier_cols].notna().all(axis=1)
    inter = en[mask].copy()
    print(f"Intersection N = {len(inter)} (y=1: {(inter._y==1).sum()}, y=0: {(inter._y==0).sum()})\n")

    # AUC on intersection (apples-to-apples)
    print("=== AUC ranking on intersection N=829 (apples-to-apples) ===")
    aucs = []
    for col, label in [
        ('plm_pred_pb', 'HHL multi-task PLM'),
        ('final_revel', 'REVEL'),
        ('final_am_score', 'AlphaMissense'),
        ('mv_esm1b_rank', 'ESM1b'),
        ('mv_primateai_score', 'PrimateAI'),
        ('final_cadd', 'CADD'),
    ]:
        a = auc(inter[col], inter._y)
        aucs.append((label, a))
    # Framework AUC: use net pts from agent run
    net_lookup = {(r['gene'], r['protein_change']): r['net_with_pp3_with_llm'] for _, r in v3.iterrows()}
    inter['fw_net'] = inter.apply(lambda r: net_lookup.get((r['gene'], r['protein_change']), 0), axis=1)
    fw_auc = auc(inter['fw_net'], inter._y)
    aucs.append(("Our framework v3++", fw_auc))
    aucs.sort(key=lambda x: -x[1])
    for label, a in aucs:
        print(f"  {label:30s}  AUC = {a:.3f}")

    # Threshold metrics on intersection
    print("\n=== Threshold metrics on intersection N=829 (same data, fair comparison) ===")
    results = []
    results.append(threshold_metrics(inter, 'final_revel', 0.773, 0.183, 'REVEL Pejaver Mod (≥0.773)'))
    results.append(threshold_metrics(inter, 'final_revel', 0.932, 0.183, 'REVEL Pejaver Strong (≥0.932)'))
    results.append(threshold_metrics(inter, 'final_am_score', 0.564, 0.34, 'AlphaMissense (Cheng 2023)'))
    results.append(threshold_metrics(inter, 'mv_esm1b_rank', 0.7, 0.3, 'ESM1b (≥0.7)'))
    results.append(threshold_metrics(inter, 'mv_primateai_score', 0.7, 0.483, 'PrimateAI (≥0.7)'))
    results.append(threshold_metrics(inter, 'final_cadd', 25, 10, 'CADD phred (≥25)'))
    results.append(threshold_metrics(inter, 'plm_pred_pb', 0.95, 0.05, 'HHL PLM (≥0.95)'))

    # Framework
    plp = ['Likely pathogenic','Pathogenic']
    blb = ['Likely benign','Benign']
    y1 = inter[inter._y == 1]
    y0 = inter[inter._y == 0]
    fw_sens = int(y1.fw_cls.isin(plp).sum())
    fw_fp = int(y0.fw_cls.isin(plp).sum())
    fw_fn = int(y1.fw_cls.isin(blb).sum())
    sens_lo, sens_hi = wilson(fw_sens, len(y1))
    fp_lo, fp_hi = wilson(fw_fp, len(y0))
    results.append({
        'method': '** Framework v3++ **',
        'N': len(inter),
        'sens': f"{fw_sens}/{len(y1)} = {100*fw_sens/max(1,len(y1)):.1f}%",
        'sens_ci': f"[{100*sens_lo:.1f}%, {100*sens_hi:.1f}%]",
        'fp': f"{fw_fp}/{len(y0)} = {100*fw_fp/max(1,len(y0)):.2f}%",
        'fp_ci': f"[{100*fp_lo:.2f}%, {100*fp_hi:.2f}%]",
        'fn': f"{fw_fn}/{len(y1)} = {100*fw_fn/max(1,len(y1)):.2f}%",
    })

    print(f"\n{'Method':35s} {'Sens':>22s} {'Sens 95% CI':>18s} {'FP':>20s} {'FP 95% CI':>18s}")
    for r in sorted(results, key=lambda x: float(x['fp'].split('=')[1].strip().rstrip('%'))):
        print(f"  {r['method']:33s} {r['sens']:>22s} {r['sens_ci']:>18s} {r['fp']:>20s} {r['fp_ci']:>18s}")


if __name__ == "__main__":
    main()
