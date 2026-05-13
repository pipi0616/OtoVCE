"""Candidate C — Mechanism-conditional evidence semantics.

For each variant with mech-aware Tier-2 LLM output:
  - PLM mechanism head's top prediction (LoF / DN / trafficking / transport_LoF)
  - LLM-extracted assay type (PS_t2_assay column)
Cross-tabulate: does LLM cite mechanism-relevant assays?

Expected:
  - LoF mechanism → cites Western blot, expression assays, function loss
  - trafficking → cites surface biotinylation, immunofluorescence localisation
  - DN → cites trans-dominant assays, co-expression with WT
  - transport_LoF → cites HCO3-/Cl- exchange, electrophysiology

OUTPUT: cross-tab + per-mechanism assay keyword frequency.
"""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"

# Mechanism-relevant assay keywords (from biology textbook / Brnich 2019)
MECH_KEYWORDS = {
    "LOF": ["western blot", "expression", "knockout", "null", "abolished",
            "abundance", "protein level", "loss of function", "splicing",
            "premature termination", "truncating"],
    "DN": ["dominant", "trans-dominant", "co-expression", "co-immunoprecipitation",
           "co-IP", "trans-dominant", "wild-type", "co-transfection",
           "heterodimer", "tetramer"],
    "trafficking": ["surface", "membrane", "biotinylation", "immunofluorescence",
                    "localization", "localisation", "ER retention", "trafficking",
                    "glycosylation", "secretion", "subcellular"],
    "transport_LOF": ["HCO3", "transport", "exchange", "channel", "current",
                      "patch-clamp", "voltage-clamp", "Cl-", "anion exchange",
                      "I-/Cl-", "ratiometric"],
}


def categorize_assay(assay_text: str, rationale_text: str) -> set[str]:
    """Return mechanism categories matching the cited assay/rationale."""
    text = (str(assay_text or "") + " " + str(rationale_text or "")).lower()
    matched = set()
    for mech, kws in MECH_KEYWORDS.items():
        for kw in kws:
            if kw.lower() in text:
                matched.add(mech)
                break
    return matched


def main():
    print("="*100)
    print("Mechanism-conditional evidence semantics audit")
    print("="*100)

    rows = []
    for split in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
        df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        # Need PLM mech context (need step1 enriched too)
        enr = pd.read_csv(ROOT / "step1_enrich/outputs" / f"enriched_{split}.csv",
                          low_memory=False)
        keep = ["gene","protein_change","plm_mech_LOF","plm_mech_DN",
                "plm_mech_trafficking","plm_mech_transport_LOF"]
        keep = [c for c in keep if c in enr.columns]
        df = df.merge(enr[keep], on=["gene","protein_change"], how="left")
        # Only variants with both mech-aware Tier-2 output AND PLM mech available
        has_t2 = df.PS_t2_rationale.notna() & df.PS_t2_rationale.ne("")
        has_plm = df.plm_mech_LOF.notna() if "plm_mech_LOF" in df.columns else pd.Series(False)
        sub = df[has_t2 & has_plm].copy()
        if len(sub) == 0:
            continue

        # Top mechanism per variant
        mech_cols = ["plm_mech_LOF","plm_mech_DN","plm_mech_trafficking","plm_mech_transport_LOF"]
        sub["plm_top_mech"] = sub[mech_cols].idxmax(axis=1).str.replace("plm_mech_","")

        # Categorize the LLM-cited assay
        sub["llm_assay_categories"] = sub.apply(
            lambda r: categorize_assay(r.get("PS_t2_assay"), r.get("PS_t2_rationale")), axis=1)
        sub["assay_matches_mech"] = sub.apply(
            lambda r: r["plm_top_mech"] in r["llm_assay_categories"], axis=1)
        sub["any_mech_assay_cited"] = sub.llm_assay_categories.apply(lambda s: len(s) > 0)
        sub["split"] = split
        rows.append(sub[["split","gene","protein_change","plm_top_mech",
                         "llm_assay_categories","assay_matches_mech","any_mech_assay_cited",
                         "PS_t2_assay","PS_t2_rationale"]])

    audit = pd.concat(rows, ignore_index=True)
    print(f"Total variants with PLM mech + LLM rationale: {len(audit)}")
    print()

    # Match rate per top-mech
    print("=== Match rate: LLM cites mechanism-relevant assay matching PLM top mech ===")
    print(f"{'PLM top mech':<18} {'N':>5} {'any_mech_cited':>15} {'match_rate':>12}")
    for mech, sub in audit.groupby("plm_top_mech"):
        any_rate = sub.any_mech_assay_cited.mean() * 100
        match_rate = sub.assay_matches_mech.mean() * 100
        print(f"{mech:<18} {len(sub):>5} {any_rate:>14.1f}% {match_rate:>11.1f}%")
    print()

    # Aggregate
    overall = audit.assay_matches_mech.mean() * 100
    any_overall = audit.any_mech_assay_cited.mean() * 100
    print(f"Overall: {len(audit)} variants, "
          f"{any_overall:.1f}% cited any mech-relevant assay, "
          f"{overall:.1f}% cited assay matching PLM top mech")
    print()

    # Random baseline for comparison: if mech-citation were random, each mech would match
    # 1/4 of the time (~25%). If mech-conditional, should be much higher.
    print(f"Random baseline (4 mechs, uniform): 25%")
    print(f"Observed match rate: {overall:.1f}% → "
          f"{'EVIDENCE OF MECH CONDITIONING' if overall > 35 else 'NOT CLEARLY MECH-CONDITIONED'}")

    # Cross-tab
    print()
    print("=== Cross-tab: PLM mech × cited assay categories ===")
    audit_long = audit.explode("llm_assay_categories")
    ct = pd.crosstab(audit_long.plm_top_mech, audit_long.llm_assay_categories.fillna("none"))
    print(ct)

    audit.to_csv(OUT / "17_mech_assay_audit.csv", index=False)
    print(f"\nWrote {OUT/'17_mech_assay_audit.csv'} ({len(audit)} variants)")


if __name__ == "__main__":
    main()
