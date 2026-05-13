"""
scripts/02_merge.py — Step 2: 合并 HHL PLM 信号 + 干净预测器

INPUT (per split, 三个 split 各一份):
  data/cache/enriched_<split>_with_hhl.parquet
  data/cache/enriched_<split>_with_clean_predictors.parquet

OUTPUT (per split):
  data/cache/enriched_<split>_with_hhl_and_clean_predictors.parquet
  ↑ 这是 Step 3 (run_agent_full.py) 的输入

跑法:
  python scripts/02_merge.py

注意:
  Join key 是 (gene, protein_change),两份 parquet 都唯一。
  跑完后 Step 3 才能用 PP3 / BP4 (干净预测器 EVE / ESM1b / PrimateAI 3-of-3 共识)。

为啥要这一步?
  早期 Step 3 只读 _with_hhl.parquet,没 join 干净预测器,导致 PP3/BP4 永远不 fire。
  这个脚本是事后补救 → 理想情况下 Step 1 富化时就该出完整版,这是设计 smell。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"

SPLITS = [
    # (output_name, hhl_source, clean_source)
    (
        "enriched_val_temporal_extended_with_hhl_and_clean_predictors.parquet",
        "enriched_val_temporal_extended_with_hhl.parquet",
        "enriched_val_temporal_extended_temporal_clean_with_clean_predictors.parquet",
    ),
    (
        "enriched_val_holdgene_otof_with_hhl_and_clean_predictors.parquet",
        "enriched_val_holdgene_otof_with_hhl.parquet",
        "enriched_val_holdgene_otof_with_clean_predictors.parquet",
    ),
    (
        "enriched_val_dvd_strong_with_hhl_and_clean_predictors.parquet",
        "enriched_val_dvd_strong_with_hhl.parquet",
        "enriched_val_dvd_strong_with_clean_predictors.parquet",
    ),
]

CLEAN_PRED_COLS = [
    "mv_eve_score",
    "mv_eve_rank",
    "mv_esm1b_score",
    "mv_esm1b_rank",
    "mv_primateai_score",
    "mv_primateai_rank",
]


def merge_one(out_name: str, hhl_name: str, clean_name: str) -> None:
    hhl = pd.read_parquet(CACHE / hhl_name)
    clean = pd.read_parquet(CACHE / clean_name)
    keep = ["gene", "protein_change"] + [c for c in CLEAN_PRED_COLS if c in clean.columns]
    clean_subset = clean[keep].drop_duplicates(["gene", "protein_change"])
    merged = hhl.merge(clean_subset, on=["gene", "protein_change"], how="left")
    assert len(merged) == len(hhl), f"row count drift: {len(merged)} vs {len(hhl)}"
    merged.to_parquet(CACHE / out_name, index=False)
    cov = {c: int(merged[c].notna().sum()) for c in CLEAN_PRED_COLS if c in merged.columns}
    print(f"  wrote {out_name} (N={len(merged)})")
    for k, v in cov.items():
        print(f"    {k}: {v}/{len(merged)}")


def main() -> None:
    for out_name, hhl_name, clean_name in SPLITS:
        print(f"\n=== {out_name} ===")
        merge_one(out_name, hhl_name, clean_name)


if __name__ == "__main__":
    main()
