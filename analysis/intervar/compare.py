"""analysis/intervar/compare.py — Fair head-to-head: v3 model vs InterVar.

Computes the metrics that go into Story A pilot decision.

INPUT (all in data/cache/):
  intervar_baseline_val_temporal_extended.parquet                (InterVar fetch)
  agent_run_val_temporal_extended_1885_llm_lit_v2_v3_pp3_active.parquet  (current v3 model)
    Columns: y, cls_baseline_no_pp3, cls_with_pp3_no_llm, cls_with_pp3_with_llm
  enriched_val_temporal_extended_temporal_clean.parquet          (ground truth y)

OUTPUT:
  analysis/intervar/outputs/pilot_story_a_<date>.md
  analysis/intervar/outputs/pilot_story_a_<date>_table.csv

WHAT IT COMPUTES (on the InterVar-query-success intersection):
  For each of 5 columns:
    1. InterVar default (intervar_class)
    2. InterVar without PP5/BP6 (strip those rules, recompute class)
    3. v3 cls_baseline_no_pp3              (rules only, PP3 off)
    4. v3 cls_with_pp3_no_llm              (rules + active PP3/BP4)
    5. v3 cls_with_pp3_with_llm            (full v3 + LLM)
  Report:
    N, Sens (P/LP recall on y=1), FPR (P/LP on y=0),
    FN rate (B/LB on y=1), VUS rate

  Plus 4-quadrant confusion matrix: InterVar default vs v3 full

Usage (from project root):
  python analysis/intervar/compare.py
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
OUT_DIR = ROOT / "analysis" / "intervar" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PLP = ("Pathogenic", "Likely pathogenic")
BLB = ("Benign", "Likely benign")


def label3(c: str) -> str:
    """Map any ACMG class string → P/LP / B/LB / VUS."""
    if c in PLP:
        return "P/LP"
    if c in BLB:
        return "B/LB"
    return "VUS"


def intervar_strip_pp5_bp6(row) -> str:
    """Recompute InterVar class with PP5 and BP6 stripped to zero.

    InterVar uses a Tavtigian-like point system. We don't reimplement it —
    instead, we use the heuristic from the old S5 doc:
      An InterVar P/LP call sustained ONLY by PP5 (with no PVS1/PS1/PS3/PS4
      co-firing) reverts to VUS when PP5 is stripped.
      An InterVar B/LB call sustained ONLY by BP6 (with no BA1/BS1/BS2/BS3
      co-firing) reverts to VUS when BP6 is stripped.
    All other classifications are kept as-is.

    This is a CONSERVATIVE strip (only flips classes that wholly depend on
    the stripped rule). The "true" recomputation would require reimplementing
    the InterVar point engine, which is overkill for this pilot.
    """
    cls = row["intervar_class"]
    cls3 = label3(cls)
    if cls3 == "P/LP":
        # Did PP5 fire?
        pp5 = (row.get("iv_PP5") or 0) > 0
        # Any other strong-pathogenic rule?
        strong_co = any(
            (row.get(f"iv_{k}") or 0) > 0
            for k in ("PVS1", "PS1", "PS2", "PS3", "PS4")
        )
        if pp5 and not strong_co:
            return "Uncertain significance"  # PP5-only → reverts to VUS
    if cls3 == "B/LB":
        bp6 = (row.get("iv_BP6") or 0) > 0
        strong_benign_co = any(
            (row.get(f"iv_{k}") or 0) > 0
            for k in ("BA1", "BS1", "BS2", "BS3", "BS4")
        )
        if bp6 and not strong_benign_co:
            return "Uncertain significance"
    return cls


def compute_metrics(df: pd.DataFrame, class_col: str) -> dict:
    """Sens / FPR / FN / VUS for a given classification column. Uses df.y."""
    cls3 = df[class_col].apply(label3)
    y1 = df.y == 1
    y0 = df.y == 0
    n = len(df)
    n_y1 = int(y1.sum())
    n_y0 = int(y0.sum())

    plp = cls3 == "P/LP"
    blb = cls3 == "B/LB"
    vus = cls3 == "VUS"

    return {
        "N": n,
        "n_y1": n_y1,
        "n_y0": n_y0,
        "Sens (P/LP|y=1)": (
            f"{int((y1 & plp).sum())}/{n_y1} = "
            f"{100*(y1 & plp).sum()/max(1,n_y1):.1f}%"
        ),
        "FPR (P/LP|y=0)": (
            f"{int((y0 & plp).sum())}/{n_y0} = "
            f"{100*(y0 & plp).sum()/max(1,n_y0):.1f}%"
        ),
        "FN (B/LB|y=1)": (
            f"{int((y1 & blb).sum())}/{n_y1} = "
            f"{100*(y1 & blb).sum()/max(1,n_y1):.1f}%"
        ),
        "VUS rate": (
            f"{int(vus.sum())}/{n} = {100*vus.sum()/max(1,n):.1f}%"
        ),
    }


def confusion_4quadrant(df: pd.DataFrame, col_a: str, col_b: str) -> pd.DataFrame:
    """4-quadrant correctness comparison vs ground-truth y.

    For each row:
      - col_a correct if (y=1 & call=P/LP) or (y=0 & call=B/LB)
      - col_b correct if (y=1 & call=P/LP) or (y=0 & call=B/LB)
    VUS counted as wrong (= unresolved).
    """
    def is_correct(row, col):
        c = label3(row[col])
        if row.y == 1 and c == "P/LP":
            return True
        if row.y == 0 and c == "B/LB":
            return True
        return False
    a_correct = df.apply(lambda r: is_correct(r, col_a), axis=1)
    b_correct = df.apply(lambda r: is_correct(r, col_b), axis=1)
    return pd.crosstab(
        a_correct.map({True: f"{col_a} correct", False: f"{col_a} wrong/VUS"}),
        b_correct.map({True: f"{col_b} correct", False: f"{col_b} wrong/VUS"}),
    )


def main() -> None:
    # ── 1. Load all three sources ──────────────────────────────────────
    iv_path = CACHE / "intervar_baseline_val_temporal_extended.parquet"
    v3_path = CACHE / "agent_run_val_temporal_extended_1885_llm_lit_v2_v3_pp3_active.parquet"
    enr_path = CACHE / "enriched_val_temporal_extended_temporal_clean.parquet"

    for p in (iv_path, v3_path, enr_path):
        if not p.exists():
            raise FileNotFoundError(f"missing input: {p}")

    iv = pd.read_parquet(iv_path)
    v3 = pd.read_parquet(v3_path)
    enr = pd.read_parquet(enr_path)

    print(f"loaded: iv={len(iv)}, v3={len(v3)}, enr={len(enr)}")

    # ── 2. Merge on (gene, protein_change) ─────────────────────────────
    # Ground truth y comes from enriched parquet (most authoritative).
    if "y" not in enr.columns:
        raise RuntimeError("enriched parquet missing 'y' column")
    truth = enr[["gene", "protein_change", "y"]].drop_duplicates(
        subset=["gene", "protein_change"]
    )

    # Drop y from v3 to avoid duplicate column on merge
    v3_slim = v3.drop(columns=[c for c in ["y"] if c in v3.columns])

    j = (
        truth
        .merge(iv, on=["gene", "protein_change"], how="inner")
        .merge(v3_slim, on=["gene", "protein_change"], how="inner")
    )
    print(f"after merge: {len(j)}")

    # ── 3. Restrict to InterVar query-success intersection ─────────────
    j = j[j["queried_ok"] & j["y"].notna()].reset_index(drop=True)
    print(f"after InterVar OK + y not null: {len(j)}")

    # ── 4. Compute "InterVar without PP5/BP6" classification ───────────
    j["intervar_no_pp5bp6"] = j.apply(intervar_strip_pp5_bp6, axis=1)

    # ── 5. Compute metrics for 5 classification columns ────────────────
    columns_to_eval = [
        ("InterVar (default)",                      "intervar_class"),
        ("InterVar (no PP5/BP6)",                   "intervar_no_pp5bp6"),
        ("v3 baseline (rules, PP3 off)",            "cls_baseline_no_pp3"),
        ("v3 + PP3/BP4 (no LLM)",                   "cls_with_pp3_no_llm"),
        ("v3 full (rules + PP3/BP4 + LLM)",         "cls_with_pp3_with_llm"),
    ]

    rows = []
    for label, col in columns_to_eval:
        m = compute_metrics(j, col)
        m["Method"] = label
        rows.append(m)
    metrics_df = pd.DataFrame(rows)
    metrics_df = metrics_df[
        ["Method", "N", "n_y1", "n_y0",
         "Sens (P/LP|y=1)", "FPR (P/LP|y=0)",
         "FN (B/LB|y=1)", "VUS rate"]
    ]

    print("\n══════ Main metrics ══════")
    print(metrics_df.to_string(index=False))

    # ── 6. 4-quadrant confusion: InterVar default vs v3 full ──────────
    cm = confusion_4quadrant(j, "intervar_class", "cls_with_pp3_with_llm")
    print("\n══════ 4-quadrant confusion: InterVar (default) vs v3 full ══════")
    print(cm)

    # ── 7. PP5 / BP6 firing audit ─────────────────────────────────────
    n_pp5_fired = int((j["iv_PP5"] > 0).sum())
    n_bp6_fired = int((j["iv_BP6"] > 0).sum())
    n_iv_plp = int(j["intervar_class"].apply(label3).eq("P/LP").sum())
    n_iv_blb = int(j["intervar_class"].apply(label3).eq("B/LB").sum())
    iv_plp = j[j["intervar_class"].apply(label3) == "P/LP"]
    iv_blb = j[j["intervar_class"].apply(label3) == "B/LB"]
    pp5_in_plp = int((iv_plp["iv_PP5"] > 0).sum())
    bp6_in_blb = int((iv_blb["iv_BP6"] > 0).sum())
    pp5_only = int(
        ((iv_plp["iv_PP5"] > 0) &
         (iv_plp[["iv_PVS1","iv_PS1","iv_PS3","iv_PS4"]].sum(axis=1) == 0)
        ).sum()
    )

    print("\n══════ PP5 / BP6 firing audit ══════")
    print(f"  PP5 fires: {n_pp5_fired}/{len(j)} ({100*n_pp5_fired/len(j):.1f}%)")
    print(f"  BP6 fires: {n_bp6_fired}/{len(j)} ({100*n_bp6_fired/len(j):.1f}%)")
    print(f"  Among InterVar P/LP (n={n_iv_plp}): PP5 fires in {pp5_in_plp} "
          f"({100*pp5_in_plp/max(1,n_iv_plp):.1f}%)")
    print(f"  Among InterVar B/LB (n={n_iv_blb}): BP6 fires in {bp6_in_blb} "
          f"({100*bp6_in_blb/max(1,n_iv_blb):.1f}%)")
    print(f"  InterVar P/LP that depend ONLY on PP5 (no PVS1/PS1/PS3/PS4): "
          f"{pp5_only}/{n_iv_plp} ({100*pp5_only/max(1,n_iv_plp):.1f}%)")

    # ── 8. Save outputs ───────────────────────────────────────────────
    today = date.today().isoformat()
    csv_path = OUT_DIR / f"pilot_story_a_{today}_metrics.csv"
    metrics_df.to_csv(csv_path, index=False)
    print(f"\n✓ wrote {csv_path}")

    md_path = OUT_DIR / f"pilot_story_a_{today}.md"
    with md_path.open("w") as f:
        f.write(f"# Story A Pilot — v3 vs InterVar ({today})\n\n")
        f.write(f"**Eval split**: val_temporal_extended\n")
        f.write(f"**Intersection N**: {len(j)} variants ")
        f.write(f"(y=1: {int((j.y==1).sum())}, y=0: {int((j.y==0).sum())})\n\n")
        f.write("## Main metrics\n\n")
        f.write(metrics_df.to_markdown(index=False))
        f.write("\n\n## 4-quadrant: InterVar default vs v3 full\n\n")
        f.write(cm.to_markdown())
        f.write(f"\n\n## PP5 / BP6 audit\n\n")
        f.write(f"- PP5 fires: {n_pp5_fired}/{len(j)} ({100*n_pp5_fired/len(j):.1f}%)\n")
        f.write(f"- BP6 fires: {n_bp6_fired}/{len(j)} ({100*n_bp6_fired/len(j):.1f}%)\n")
        f.write(f"- Among InterVar P/LP (n={n_iv_plp}): PP5 fires in "
                f"{pp5_in_plp} ({100*pp5_in_plp/max(1,n_iv_plp):.1f}%)\n")
        f.write(f"- Among InterVar B/LB (n={n_iv_blb}): BP6 fires in "
                f"{bp6_in_blb} ({100*bp6_in_blb/max(1,n_iv_blb):.1f}%)\n")
        f.write(f"- **InterVar P/LP depending ONLY on PP5**: "
                f"{pp5_only}/{n_iv_plp} ({100*pp5_only/max(1,n_iv_plp):.1f}%)\n")
        f.write("\n## Story A go/no-go\n\n")
        f.write("Hard criteria for committing to Story A as paper main result:\n")
        f.write("- VUS reduction ≥ 15 percentage points vs InterVar default → ")
        f.write("**check above table**\n")
        f.write("- Sens not dropped vs InterVar default → **check above table**\n")
        f.write("- FPR not increased vs InterVar default → **check above table**\n")
    print(f"✓ wrote {md_path}")


if __name__ == "__main__":
    main()
