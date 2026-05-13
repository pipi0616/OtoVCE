"""Score PLM mechanism head + LLM-extraction predictions on Wasano 2019
SLC26A4 51-variant mechanism ground-truth table.

Wasano et al. 2019 (PMID 31599023) systematically tested 51 SLC26A4
variants in HEK293T stable lines: HCO3-/Cl- antiport activity (% WT)
+ subcellular localization. We classify each variant per Wasano:

  - WT-like           activity > 80% (functional, likely benign-leaning)
  - trafficking       ER-only / questionable PM localization
  - transport_LOF     PM localized but reduced activity

This is the gold-standard mechanism-class ground truth for SLC26A4
missense — directly comparable to our PLM mechanism head and LLM
literature mechanism extraction.

Goal: quantify mechanism-class accuracy of PLM head vs Wasano labels
on the variants present in our val_temporal_extended split.
"""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path

import pandas as pd

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")


def parse_aa_change(variant_name: str) -> tuple[str, int, str]:
    """Parse e.g. 'R409H' or 'p.R409H' → (R, 409, H)."""
    s = variant_name.replace("p.", "").strip()
    return s[0], int(s[1:-1]), s[-1]


def to_three_letter(short_pc: str) -> str:
    """Convert 'R409H' to 'Arg409His' (DVD format)."""
    aa_map = {
        'A': 'Ala', 'R': 'Arg', 'N': 'Asn', 'D': 'Asp', 'C': 'Cys',
        'E': 'Glu', 'Q': 'Gln', 'G': 'Gly', 'H': 'His', 'I': 'Ile',
        'L': 'Leu', 'K': 'Lys', 'M': 'Met', 'F': 'Phe', 'P': 'Pro',
        'S': 'Ser', 'T': 'Thr', 'W': 'Trp', 'Y': 'Tyr', 'V': 'Val',
    }
    aa1, pos, aa2 = parse_aa_change(short_pc)
    return f"{aa_map[aa1]}{pos}{aa_map[aa2]}"


def main():
    wasano = json.loads(Path("/tmp/wasano_2019_table.json").read_text())
    print(f"Wasano 2019 SLC26A4 ground truth: {len(wasano)} variants")
    wasano_classes = Counter(w["wasano_class"] for w in wasano)
    print(f"  Class distribution: {dict(wasano_classes)}")

    # Load enriched data + PLM predictions (val_temporal_extended)
    en = pd.read_parquet(
        CACHE / "enriched_val_temporal_extended_with_hhl_and_clean_predictors.parquet"
    )
    en_slc = en[en.gene == "SLC26A4"].copy()
    en_slc.set_index("protein_change", inplace=True)
    print(f"\nSLC26A4 variants in val_temporal_extended: {len(en_slc)}")

    rows = []
    overlap = 0
    for w in wasano:
        pc_three = to_three_letter(w["variant"])
        if pc_three not in en_slc.index:
            continue
        overlap += 1
        er = en_slc.loc[pc_three]
        if isinstance(er, pd.DataFrame): er = er.iloc[0]

        plm_LOF = er.get("plm_mech_LOF")
        plm_DN = er.get("plm_mech_DN")
        plm_traf = er.get("plm_mech_trafficking")
        plm_trans = er.get("plm_mech_transport_LOF")
        if pd.isna(plm_LOF):
            continue

        # Pick PLM top mechanism class
        mech_scores = {
            "LOF": plm_LOF,
            "DN": plm_DN,
            "trafficking": plm_traf,
            "transport_LOF": plm_trans,
        }
        plm_top = max(mech_scores, key=mech_scores.get)

        # Compute agreement with Wasano label
        wasano_class = w["wasano_class"]
        if wasano_class == "WT-like":
            mech_agree = "WT-like (any prediction OK)"
        else:
            # Wasano labels are trafficking or transport_LOF
            # PLM should match
            if plm_top == wasano_class:
                mech_agree = "yes"
            elif plm_top in ("trafficking", "transport_LOF"):
                # Both are SLC26A4-mechanism categories
                mech_agree = "partial (other SLC26A4 mech)"
            else:
                # PLM said LOF or DN
                mech_agree = "no"

        rows.append({
            "variant": w["variant"],
            "wasano_class": wasano_class,
            "wasano_activity_pct": w["activity_pct"],
            "wasano_loc": w["loc"],
            "plm_LOF": round(plm_LOF, 3),
            "plm_DN": round(plm_DN, 3),
            "plm_traf": round(plm_traf, 3),
            "plm_trans": round(plm_trans, 3),
            "plm_top": plm_top,
            "plm_pb": round(er.get("plm_pred_pb"), 3),
            "plm_dbgain": round(er.get("plm_dbgain_pred"), 3),
            "mech_agree": mech_agree,
            "y": int(er.get("_y", -1)) if "_y" in er.index else None,
        })

    df = pd.DataFrame(rows)
    print(f"\nWasano variants present in our val_temporal: {len(df)}/{len(wasano)}")
    print(f"\nWasano-class distribution in overlap:")
    print(df.wasano_class.value_counts().to_string())

    print(f"\nPLM top-mechanism distribution in overlap:")
    print(df.plm_top.value_counts().to_string())

    print(f"\nMechanism agreement (PLM vs Wasano) — only on non-WT-like (n={(df.wasano_class != 'WT-like').sum()}):")
    non_wt = df[df.wasano_class != "WT-like"]
    print(non_wt.mech_agree.value_counts().to_string())

    print(f"\n=== Confusion matrix ===")
    non_wt_real = df[df.wasano_class.isin(["trafficking", "transport_LOF"])]
    print(pd.crosstab(non_wt_real.wasano_class, non_wt_real.plm_top, margins=True))

    # Save full table
    df.to_csv("/tmp/wasano_plm_comparison.csv", index=False)
    print(f"\nSaved per-variant table to /tmp/wasano_plm_comparison.csv")

    # Headline numbers
    n_traffic = (df.wasano_class == "trafficking").sum()
    n_traffic_plm = ((df.wasano_class == "trafficking") & (df.plm_top == "trafficking")).sum()
    n_trans = (df.wasano_class == "transport_LOF").sum()
    n_trans_plm = ((df.wasano_class == "transport_LOF") & (df.plm_top == "transport_LOF")).sum()
    n_wt = (df.wasano_class == "WT-like").sum()
    n_wt_plm_lof_or_dn = ((df.wasano_class == "WT-like") & (df.plm_top.isin(["LOF","DN"]))).sum()

    print(f"\n=== Headline ===")
    print(f"  Trafficking variants: PLM correctly identifies {n_traffic_plm}/{n_traffic} = {100*n_traffic_plm/max(1,n_traffic):.1f}%")
    print(f"  Transport_LOF variants: PLM correctly identifies {n_trans_plm}/{n_trans} = {100*n_trans_plm/max(1,n_trans):.1f}%")
    print(f"  WT-like variants: PLM puts {n_wt_plm_lof_or_dn}/{n_wt} = {100*n_wt_plm_lof_or_dn/max(1,n_wt):.1f}% in LOF/DN (still pathogenic-leaning categories)")


if __name__ == "__main__":
    main()
