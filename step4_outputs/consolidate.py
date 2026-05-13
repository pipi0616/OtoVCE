"""step4_outputs/consolidate.py — Final clinical-output consolidator.

Combines step3's classification + step1's PLM mechanism / dB-gain (cited
external HL-disease-specific PLM) + AAV-OTOF eligibility tier into a
single per-variant clinical report.

INPUT:
  step3_llm/outputs/aggregated_<split>.csv      (final_class, p_post_step3)
  step1_enrich/outputs/enriched_<split>.csv     (plm_mech_*, plm_dbgain_pred,
                                                 domain_name)

OUTPUT:
  step4_outputs/clinical_report_<split>.csv

USAGE:
  python step4_outputs/consolidate.py                       # all splits
  python step4_outputs/consolidate.py val_temporal_extended # one or more
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rules.aav_otof_eligibility import classify_eligibility  # noqa: E402

OUT_DIR = ROOT / "step4_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REGISTERED_SPLITS = [
    "val_temporal_extended",
    "val_holdgene_otof",
    "val_dvd_strong",
]

MECH_COLS = ["plm_mech_LOF", "plm_mech_DN", "plm_mech_trafficking",
             "plm_mech_transport_LOF"]
MECH_NAMES = {"plm_mech_LOF": "LoF", "plm_mech_DN": "DN",
              "plm_mech_trafficking": "trafficking",
              "plm_mech_transport_LOF": "transport_LOF"}


def top_mechanism(row) -> tuple[str, float]:
    """Return (top_mechanism_name, top_probability) from PLM mech columns."""
    probs = {c: row.get(c) for c in MECH_COLS}
    valid = {c: p for c, p in probs.items() if pd.notna(p)}
    if not valid:
        return "unavailable", float("nan")
    top_col = max(valid, key=valid.get)
    top_prob = valid[top_col]
    runner = sorted(valid.values(), reverse=True)[1] if len(valid) > 1 else 0.0
    if top_prob < 0.4 or (top_prob - runner) < 0.10:
        return "ambiguous", top_prob
    return MECH_NAMES.get(top_col, top_col), float(top_prob)


def summarize(row) -> str:
    """Generate a short clinical-action sentence."""
    parts = [f"{row.final_class} (p={row.p_post_step3:.2f})"]
    if row.mechanism_top not in ("unavailable", "ambiguous"):
        parts.append(f"{row.mechanism_top} mechanism")
    if pd.notna(row.db_gain_pred):
        parts.append(f"predicted dB-gain {row.db_gain_pred:+.1f}")
    if row.aav_otof_tier and row.aav_otof_tier != "AAV_ineligible":
        parts.append(row.aav_otof_tier.replace("_", " "))
    return "; ".join(parts)


def process_split(split: str) -> Path | None:
    agg_path = ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv"
    enr_path = ROOT / "step1_enrich/outputs" / f"enriched_{split}.csv"
    if not agg_path.exists():
        print(f"  [{split}] ⏭  step3 missing: {agg_path.name}")
        return None
    if not enr_path.exists():
        print(f"  [{split}] ⏭  step1 missing: {enr_path.name}")
        return None
    agg = pd.read_csv(agg_path)
    enr = pd.read_csv(enr_path, low_memory=False)
    keep_cols = ["gene", "protein_change"] + MECH_COLS + ["plm_dbgain_pred", "domain_name"]
    keep_cols = [c for c in keep_cols if c in enr.columns]
    df = agg.merge(enr[keep_cols], on=["gene", "protein_change"], how="left")

    mechs = df.apply(top_mechanism, axis=1)
    df["mechanism_top"] = [m[0] for m in mechs]
    df["mechanism_prob"] = [m[1] for m in mechs]
    df["db_gain_pred"] = df.get("plm_dbgain_pred")

    # AAV-OTOF eligibility
    aav_records = []
    for _, r in df.iterrows():
        eligibility = classify_eligibility(r, r.final_class, int(r.net_pts_step3))
        aav_records.append({
            "aav_otof_tier": eligibility.tier,
            "aav_otof_reason": eligibility.reason,
            "aav_in_critical_domain": eligibility.in_critical_domain,
            "aav_is_lof": eligibility.is_lof,
        })
    aav_df = pd.DataFrame(aav_records, index=df.index)
    df = pd.concat([df, aav_df], axis=1)

    df["clinical_summary"] = df.apply(summarize, axis=1)

    out_cols = ["gene", "protein_change", "aa_pos", "y",
                "final_class", "p_post_step3",
                "mechanism_top", "mechanism_prob",
                "db_gain_pred",
                "aav_otof_tier", "aav_otof_reason",
                "aav_in_critical_domain", "aav_is_lof",
                "clinical_summary"]
    out_cols = [c for c in out_cols if c in df.columns]
    out_df = df[out_cols]
    csv_out = OUT_DIR / f"clinical_report_{split}.csv"
    out_df.to_csv(csv_out, index=False)
    print(f"  [{split}] ✓ wrote {csv_out.relative_to(ROOT)} "
          f"({len(out_df)} rows × {len(out_df.columns)} cols)")
    aav_dist = out_df.aav_otof_tier.value_counts().to_dict()
    print(f"    AAV-OTOF tier distribution: {aav_dist}")
    if "OTOF" in df.gene.values:
        otof = out_df[out_df.gene == "OTOF"]
        print(f"    OTOF variants: {len(otof)}")
        print(f"      Eligible/Likely-eligible: "
              f"{(otof.aav_otof_tier.isin(['AAV_eligible','AAV_likely_eligible'])).sum()}")
    return csv_out


def main() -> None:
    splits = sys.argv[1:] if len(sys.argv) > 1 else REGISTERED_SPLITS
    print(f"step4 consolidate — building 4-output clinical reports for "
          f"{len(splits)} split(s)")
    for s in splits:
        process_split(s)


if __name__ == "__main__":
    main()
