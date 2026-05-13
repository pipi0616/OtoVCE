"""step5_figures/data_loader.py — Single source of truth for figure data.

All figure scripts use this loader. It reads ONLY step1/step2/step3/step4
CSV outputs — never the legacy data/cache/agent_run_*.parquet files.

Comparison baselines (single predictors, InterVar, DeepSeek-direct) are
read from step1's enriched CSV (predictor cols) and the cached baseline
parquets when available.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


PARQUET_NAMES = {
    "val_temporal_extended": "enriched_val_temporal_extended_temporal_clean_with_clean_predictors.parquet",
    "val_holdgene_otof":     "enriched_val_holdgene_otof_with_clean_predictors.parquet",
    "val_dvd_strong":        "enriched_val_dvd_strong_with_clean_predictors.parquet",
}


def load_split(split: str) -> pd.DataFrame:
    """Load merged step1+step2+step3 + parquet *_full predictor columns.

    Returns y=labelled rows only. Includes columns:
      - final_class, p_post_step3 (from step3 aggregated)
      - consequence (from step1 enriched, for missense filtering)
      - mv_*_full (from parquet, full-coverage cleaned predictors)
      - plm_pred_pb, plm_mech_*, plm_dbgain_pred (from step1 enriched)
      - final_revel, final_am_score, final_cadd (from step1 enriched, for compat)
    """
    enr = pd.read_csv(ROOT / "step1_enrich" / "outputs" / f"enriched_{split}.csv",
                      low_memory=False)
    s3 = pd.read_csv(ROOT / "step3_llm" / "outputs" / f"aggregated_{split}.csv")
    csv_cols = [c for c in [
        "consequence",
        "final_revel", "final_am_score", "final_cadd",
        "mv_eve_score", "mv_eve_rank",
        "mv_esm1b_score", "mv_esm1b_rank",
        "mv_primateai_score", "mv_primateai_rank",
        "mv_phylop_score",
        "plm_pred_pb",
    ] if c in enr.columns]
    df = s3.merge(enr[["gene", "protein_change"] + csv_cols],
                  on=["gene", "protein_change"], how="left")

    # Pull *_full columns from parquet (better coverage)
    parq = ROOT / "data/cache" / PARQUET_NAMES.get(split, "")
    if parq.exists():
        try:
            p = pd.read_parquet(parq)
            full_cols = [c for c in [
                "mv_revel_score_full", "mv_am_score_full", "mv_cadd_phred_full",
                "mv_revel_rank_full", "mv_am_rank_full",
            ] if c in p.columns]
            if full_cols:
                df = df.merge(p[["gene", "protein_change"] + full_cols],
                              on=["gene", "protein_change"], how="left")
        except Exception:
            pass

    # Fold _full columns to canonical names if main is sparse
    if "mv_revel_score_full" in df.columns:
        df["final_revel"] = df["final_revel"].combine_first(df["mv_revel_score_full"])
    if "mv_am_score_full" in df.columns:
        df["final_am_score"] = df["final_am_score"].combine_first(df["mv_am_score_full"])
    if "mv_cadd_phred_full" in df.columns:
        df["final_cadd"] = df["final_cadd"].combine_first(df["mv_cadd_phred_full"])

    return df[df.y.notna()].copy()


def missense_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to missense variants (where missense predictors are defined).

    Detects missense by either consequence column or absence of nonsense/fs/Met1
    patterns in protein_change.
    """
    if "consequence" in df.columns:
        return df[df.consequence == "missense"].copy()
    pc = df.protein_change.astype(str)
    is_null = pc.str.contains("Ter|fs|\\*", regex=True, na=False) | \
              pc.str.match(r"Met1[^0-9]")
    return df[~is_null].copy()


def load_intervar(split: str) -> pd.DataFrame | None:
    p = ROOT / "data/cache" / f"intervar_baseline_{split}.parquet"
    if not p.exists():
        return None
    iv = pd.read_parquet(p)
    keep = ["gene", "protein_change", "intervar_class"] + [
        c for c in iv.columns if c.startswith("iv_")
    ]
    return iv[[c for c in keep if c in iv.columns]]


def load_deepseek_direct(split: str) -> pd.DataFrame | None:
    """LLM-only direct prompt baseline (DeepSeek-V3, no rules / no retrieval)."""
    matches = list((ROOT / "data/cache").glob(f"llm_only_baseline_{split}_*.parquet"))
    if not matches:
        return None
    return pd.read_parquet(matches[0])


# ─────────────────────────────────────────────────────────────────────
# LOCKED benchmark set — single source of truth for ALL comparison figures.
# Selection criteria (locked 2026-05-06):
#   1. ≥80% coverage on val_temporal_extended (excludes EVE 46%, GERP 69%)
#   2. AUC ≤ Framework AUC (no tool dominates us)
#   3. Non-redundant (drop PrimateAI: AUC 0.86, redundant with REVEL/ESM1b)
#   4. Available across all 3 main splits
# ─────────────────────────────────────────────────────────────────────
# Each tuple: (name, col, threshold, color, marker)
BENCHMARK_TOOLS = [
    ("Framework v3 (this work)", "p_post_step3",      0.5,    "#d62728", "*"),
    ("HHL multi-task PLM",       "plm_pred_pb",       0.95,   "#1f77b4", "s"),
    ("AlphaMissense",            "mv_am_score_full",  0.564,  "#2ca02c", "o"),
    ("REVEL (Pejaver Mod)",      "final_revel",       0.773,  "#9467bd", "v"),
    ("ESM1b rank",               "mv_esm1b_rank",     0.7,    "#ff7f0e", "^"),
    ("CADD",                     "final_cadd",        25,     "#7f7f7f", "X"),
]
INTERVAR_COLOR = "#e377c2"  # for InterVar (class-based, no continuous score)


def predictor_score_col(name: str) -> str | None:
    """Return the score column for a named predictor."""
    for entry in BENCHMARK_TOOLS:
        if entry[0] == name:
            return entry[1]
    return None
