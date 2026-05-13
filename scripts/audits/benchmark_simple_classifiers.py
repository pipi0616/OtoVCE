"""Benchmark simple-classifier baselines on val_temporal_extended:
single-predictor thresholds for REVEL / AlphaMissense / EVE / ESM1b /
PrimateAI / CADD. Each acts as a "raw classifier": variant predicted
P/LP if score >= threshold, B/LB if score <= benign_threshold, otherwise
VUS.

Thresholds use:
  - Pejaver 2022 calibrated cuts where available (REVEL Strong=0.932,
    Mod=0.773, Sup=0.644)
  - AlphaMissense default cuts (P >= 0.564, B <= 0.34 — Cheng 2023)
  - Published cuts for EVE, ESM1b, PrimateAI

Comparison metric: sensitivity at controlled false-positive rate, AUC.
"""
from __future__ import annotations
import math
from pathlib import Path

import pandas as pd
import numpy as np

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n
    den = 1 + z*z/n
    cen = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return max(0.0, cen-half), min(1.0, cen+half)


def auc_simple(scores: pd.Series, y: pd.Series) -> float:
    """Mann-Whitney AUC for binary y; ignore NaN scores."""
    valid = scores.notna()
    s = scores[valid].values
    yy = y[valid].values
    pos = s[yy == 1]
    neg = s[yy == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    n_pos = len(pos)
    n_neg = len(neg)
    n_pairs = n_pos * n_neg
    # Compute ranks
    all_s = np.concatenate([pos, neg])
    ranks = pd.Series(all_s).rank().values
    pos_ranks_sum = ranks[:n_pos].sum()
    auc = (pos_ranks_sum - n_pos * (n_pos + 1) / 2) / n_pairs
    return auc


def benchmark_threshold(df: pd.DataFrame, score_col: str, p_thresh: float,
                         b_thresh: float | None, label: str):
    """Apply binary threshold and compute sens / FP / FN."""
    valid = df[score_col].notna()
    sub = df[valid].copy()
    if len(sub) == 0:
        print(f"  {label:35s}  no data")
        return
    sub['cls'] = 'VUS'
    sub.loc[sub[score_col] >= p_thresh, 'cls'] = 'LP'
    if b_thresh is not None:
        sub.loc[sub[score_col] <= b_thresh, 'cls'] = 'LB'

    y1 = sub.y == 1
    y0 = sub.y == 0
    sens = int(((sub.cls == 'LP') & y1).sum())
    n_y1 = int(y1.sum())
    fp = int(((sub.cls == 'LP') & y0).sum())
    n_y0 = int(y0.sum())
    fn = int(((sub.cls == 'LB') & y1).sum())

    sens_lo, sens_hi = wilson(sens, n_y1)
    fp_lo, fp_hi = wilson(fp, n_y0)
    auc = auc_simple(df[score_col], df.y)

    print(f"  {label:35s}  N={len(sub)}/{len(df)}  "
          f"sens={sens}/{n_y1}={100*sens/max(1,n_y1):4.1f}% [{100*sens_lo:.1f}, {100*sens_hi:.1f}]  "
          f"FP={fp}/{n_y0}={100*fp/max(1,n_y0):.2f}%  "
          f"FN={fn}/{n_y1}={100*fn/max(1,n_y1):.2f}%  "
          f"AUC={auc:.3f}")


def benchmark_split(split_name, fname_en, fname_v3):
    en = pd.read_parquet(CACHE / fname_en)
    v3 = pd.read_parquet(CACHE / fname_v3)
    y_lookup = {(r['gene'], r['protein_change']): r['y'] for _, r in v3.iterrows()}
    en['y'] = en.apply(lambda r: y_lookup.get((r['gene'], r['protein_change']), -1), axis=1)
    en = en[en.y.isin([0, 1])]
    print(f"\n=== {split_name} (N={len(en)}, y=1: {(en.y==1).sum()}, y=0: {(en.y==0).sum()}) ===\n")

    print("Single-predictor thresholds:")
    benchmark_threshold(en, 'final_revel', 0.773, 0.183, 'REVEL Pejaver Mod (>=0.773)')
    benchmark_threshold(en, 'final_revel', 0.932, 0.183, 'REVEL Pejaver Strong (>=0.932)')
    benchmark_threshold(en, 'final_revel', 0.5, 0.183, 'REVEL default 0.5')
    benchmark_threshold(en, 'final_am_score', 0.564, 0.34, 'AlphaMissense (Cheng 2023)')
    benchmark_threshold(en, 'final_am_score', 0.7, 0.34, 'AlphaMissense strict 0.7')
    benchmark_threshold(en, 'mv_eve_score', 0.5, 0.34, 'EVE (Frazer 2021)')
    benchmark_threshold(en, 'mv_eve_score', 0.95, 0.34, 'EVE Pejaver Strong')
    benchmark_threshold(en, 'mv_esm1b_rank', 0.7, 0.3, 'ESM1b (Brandes 2023)')
    benchmark_threshold(en, 'mv_primateai_score', 0.7, 0.483, 'PrimateAI (Sundaram 2018)')
    benchmark_threshold(en, 'final_cadd', 25, 10, 'CADD phred (>=25)')
    benchmark_threshold(en, 'final_cadd', 30, 10, 'CADD phred (>=30, strict)')

    # HL-specific PLM (just plm_pred_pb thresholds)
    benchmark_threshold(en, 'plm_pred_pb', 0.5, 0.1, 'HHL PLM pb (default 0.5)')
    benchmark_threshold(en, 'plm_pred_pb', 0.95, 0.05, 'HHL PLM pb (>=0.95)')

    # AUC ranking
    print("\n=== AUC ranking on val_temporal ===")
    auc_data = []
    for col, label in [
        ('final_revel', 'REVEL'),
        ('final_am_score', 'AlphaMissense'),
        ('mv_eve_score', 'EVE'),
        ('mv_esm1b_rank', 'ESM1b'),
        ('mv_primateai_score', 'PrimateAI'),
        ('final_cadd', 'CADD'),
        ('plm_pred_pb', 'HHL multi-task PLM'),
    ]:
        if col in en.columns:
            auc = auc_simple(en[col], en.y)
            valid_n = en[col].notna().sum()
            auc_data.append((label, auc, valid_n))
    auc_data.sort(key=lambda x: -x[1])
    for label, auc, n in auc_data:
        print(f"  {label:25s}  AUC={auc:.3f}  (N={n})")

    # And our framework's net point AUC
    fw_score = v3.set_index(['gene','protein_change']).net_with_pp3_with_llm
    en2 = en.set_index(['gene','protein_change'])
    en2['fw_net'] = fw_score
    en2 = en2.reset_index()
    auc_fw = auc_simple(en2.fw_net, en2.y)
    print(f"  {'Our framework (net pts)':25s}  AUC={auc_fw:.3f}")


def main():
    benchmark_split("val_temporal_extended",
                    "enriched_val_temporal_extended_with_hhl_and_clean_predictors.parquet",
                    "agent_run_val_temporal_extended_1885_llm_lit_v2_v3_pp3_active.parquet")
    benchmark_split("val_holdgene_otof",
                    "enriched_val_holdgene_otof_with_hhl_and_clean_predictors.parquet",
                    "agent_run_val_holdgene_otof_205_mech_aware_v2_v3_pp3_active.parquet")
    benchmark_split("val_dvd_strong (full 2208)",
                    "enriched_val_dvd_strong_with_hhl_and_clean_predictors.parquet",
                    "agent_run_val_dvd_strong_1000_mech_aware_v2_v3_pp3_active.parquet")


if __name__ == "__main__":
    main()
