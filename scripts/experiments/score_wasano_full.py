"""Score PLM mechanism head against the FULL Wasano 2019 SLC26A4 51-variant
ground-truth table (not just the 15 in val_temporal).

PLM predictions pooled from all available `delta_mt` prediction CSVs
across all data splits.
"""
import json
from pathlib import Path
from collections import Counter

import pandas as pd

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
    return f"{aa_map[short_pc[0]]}{short_pc[1:-1]}{aa_map[short_pc[-1]]}"


def main():
    wasano = json.loads(Path("/tmp/wasano_2019_table.json").read_text())
    print(f"Wasano 2019 ground truth: {len(wasano)} SLC26A4 variants")

    # Pool PLM predictions
    dfs = []
    for f in PLM_FILES:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f"  skip {f}: {e}")
    plm = pd.concat(dfs, ignore_index=True).drop_duplicates(['gene','protein_change'])
    plm_slc = plm[plm.gene == "SLC26A4"]
    plm_slc_idx = plm_slc.set_index("protein_change")
    print(f"PLM predictions for SLC26A4: {len(plm_slc)} variants")

    rows = []
    for w in wasano:
        pc = parse_aa(w["variant"])
        if pc not in plm_slc_idx.index:
            continue
        er = plm_slc_idx.loc[pc]
        if isinstance(er, pd.DataFrame): er = er.iloc[0]

        mech_scores = {
            "LOF": er.plm_mech_LOF,
            "DN": er.plm_mech_DN,
            "trafficking": er.plm_mech_trafficking,
            "transport_LOF": er.plm_mech_transport_LOF,
        }
        plm_top = max(mech_scores, key=mech_scores.get)

        wasano_class = w["wasano_class"]
        if wasano_class == "WT-like":
            mech_agree = "WT-like (any prediction OK)"
        else:
            if plm_top == wasano_class:
                mech_agree = "yes"
            elif plm_top in ("trafficking", "transport_LOF"):
                mech_agree = "partial (other SLC26A4 mech)"
            else:
                mech_agree = "no"

        rows.append({
            "variant": w["variant"],
            "wasano_class": wasano_class,
            "wasano_activity_pct": w["activity_pct"],
            "wasano_loc": w["loc"],
            "plm_LOF": round(er.plm_mech_LOF, 3),
            "plm_DN": round(er.plm_mech_DN, 3),
            "plm_traf": round(er.plm_mech_trafficking, 3),
            "plm_trans": round(er.plm_mech_transport_LOF, 3),
            "plm_top": plm_top,
            "plm_pb": round(er.plm_pred_pb, 3),
            "plm_dbgain": round(er.plm_dbgain_pred, 3),
            "mech_agree": mech_agree,
        })

    df = pd.DataFrame(rows)
    print(f"\nWasano variants with PLM predictions: {len(df)}/{len(wasano)}")

    print("\n=== Wasano-class confusion matrix ===")
    cm = pd.crosstab(df.wasano_class, df.plm_top, margins=True)
    print(cm)

    # Accuracy per Wasano class
    print("\n=== Per-class accuracy ===")
    for wc in ['trafficking', 'transport_LOF', 'WT-like']:
        sub = df[df.wasano_class == wc]
        if wc == "WT-like":
            # WT-like: prediction is "fine" if PLM puts it anywhere except a strong pathogenic class
            # But PLM doesn't have a "WT-like" output, so just count how it categorizes them
            print(f"  {wc} (n={len(sub)}): PLM top = {dict(Counter(sub.plm_top))}")
        else:
            correct = (sub.plm_top == wc).sum()
            partial = sub.plm_top.isin(['trafficking','transport_LOF']).sum() - correct
            wrong = len(sub) - correct - partial
            print(f"  {wc} (n={len(sub)}): correct={correct} ({100*correct/max(1,len(sub)):.1f}%), "
                  f"partial-SLC-mech={partial}, wrong-non-SLC-mech={wrong}")

    print(f"\n=== Mechanism agreement summary ===")
    non_wt = df[df.wasano_class != "WT-like"]
    print(non_wt.mech_agree.value_counts().to_string())
    print(f"\nTotal yes: {(non_wt.mech_agree == 'yes').sum()}/{len(non_wt)} = "
          f"{100*(non_wt.mech_agree == 'yes').sum()/max(1,len(non_wt)):.1f}%")
    print(f"Total partial: {(non_wt.mech_agree == 'partial (other SLC26A4 mech)').sum()}/{len(non_wt)} = "
          f"{100*(non_wt.mech_agree == 'partial (other SLC26A4 mech)').sum()/max(1,len(non_wt)):.1f}%")
    print(f"Total no: {(non_wt.mech_agree == 'no').sum()}/{len(non_wt)} = "
          f"{100*(non_wt.mech_agree == 'no').sum()/max(1,len(non_wt)):.1f}%")

    df.to_csv("/tmp/wasano_full_plm.csv", index=False)
    print(f"\nSaved /tmp/wasano_full_plm.csv")


if __name__ == "__main__":
    main()
