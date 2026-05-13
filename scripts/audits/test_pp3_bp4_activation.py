"""Quantify how much sensitivity is recovered by activating PP3/BP4
(currently dormant in production because the clean-predictor columns
EVE / ESM1b / PrimateAI were never joined into the production parquet).

Compares two configurations on the rule-engine-only path (no LLM):
  (A) baseline: enriched_<split>_with_hhl.parquet — clean predictors absent
      → PP3 / BP4 cannot fire
  (B) merged:   enriched_<split>_with_hhl_and_clean_predictors.parquet
      → PP3 / BP4 fire by 2-of-3 consensus on clean predictors

Reports added-LP-or-stronger and added-FP per split.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rules.context import variant_from_row  # noqa: E402
from src.rules.hl_vcep_engine import run_rules, tavtigian_score  # noqa: E402

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"

SPLITS = [
    "val_temporal_extended",
    "val_holdgene_otof",
    "val_dvd_strong",
]


def classify_split(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    rows = []
    for _, row in df.iterrows():
        v = variant_from_row(row)
        results = run_rules(v, with_agent=False)
        score = tavtigian_score(results)
        rows.append(
            dict(
                gene=row["gene"],
                protein_change=row["protein_change"],
                y=row["y"],
                cls=score["classification"],
                net_pts=score["net_pts"],
                pp3_fired=results["PP3"].triggered,
                bp4_fired=results["BP4"].triggered,
            )
        )
    return pd.DataFrame(rows)


def summarize(name: str, df: pd.DataFrame) -> dict:
    plp = df.cls.isin(["Likely pathogenic", "Pathogenic"])
    blb = df.cls.isin(["Likely benign", "Benign"])
    y1 = df.y == 1
    y0 = df.y == 0
    return dict(
        name=name,
        n=len(df),
        sens=int((y1 & plp).sum()),
        n_y1=int(y1.sum()),
        fp=int((y0 & plp).sum()),
        fn=int((y1 & blb).sum()),
        pp3_fired=int(df.pp3_fired.sum()),
        bp4_fired=int(df.bp4_fired.sum()),
    )


def main() -> None:
    for split in SPLITS:
        print(f"\n=== {split} ===", flush=True)
        a_path = CACHE / f"enriched_{split}_with_hhl.parquet"
        b_path = CACHE / f"enriched_{split}_with_hhl_and_clean_predictors.parquet"
        if not a_path.exists() or not b_path.exists():
            print(f"  missing parquet, skip")
            continue

        a = classify_split(a_path)
        b = classify_split(b_path)

        sa = summarize("baseline (no clean preds)", a)
        sb = summarize("with PP3/BP4 active", b)

        for s in (sa, sb):
            sens_pct = 100.0 * s["sens"] / max(1, s["n_y1"])
            print(
                f"  {s['name']:30s}  "
                f"sens={s['sens']}/{s['n_y1']}={sens_pct:.1f}%  "
                f"FP={s['fp']}  FN={s['fn']}  "
                f"PP3={s['pp3_fired']}  BP4={s['bp4_fired']}"
            )
        delta_sens = sb["sens"] - sa["sens"]
        delta_fp = sb["fp"] - sa["fp"]
        delta_fn = sb["fn"] - sa["fn"]
        print(
            f"  Δ sens={delta_sens:+d} (in pp: "
            f"{100.0 * delta_sens / max(1, sa['n_y1']):+.1f})"
            f"   Δ FP={delta_fp:+d}   Δ FN={delta_fn:+d}"
        )


if __name__ == "__main__":
    main()
