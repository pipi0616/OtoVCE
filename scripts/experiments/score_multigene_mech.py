"""Score PLM mechanism head against multi-gene mechanism ground truth (N=120+)
spanning Wasano2019 SLC26A4 + KCNQ1 patch-clamp + collagen Gly-X-Y + GJB2 +
MYO7A + others.

Pool PLM predictions across all data splits.
"""
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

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
        'A':'Ala','R':'Arg','N':'Asn','D':'Asp','C':'Cys','E':'Glu','Q':'Gln',
        'G':'Gly','H':'His','I':'Ile','L':'Leu','K':'Lys','M':'Met','F':'Phe',
        'P':'Pro','S':'Ser','T':'Thr','W':'Trp','Y':'Tyr','V':'Val',
    }
    m = re.match(r"([A-Z])(\d+)([A-Z])$", short_pc)
    if m:
        return f"{aa_map[m.group(1)]}{m.group(2)}{aa_map[m.group(3)]}"
    m2 = re.match(r"([A-Z])(\d+)Ter$", short_pc)
    if m2:
        return f"{aa_map[m2.group(1)]}{m2.group(2)}Ter"
    return short_pc


def main():
    gt = json.loads(Path("/tmp/multigene_mech_ground_truth.json").read_text())['variants']
    print(f"Multi-gene mech ground truth: N={len(gt)}")
    by_gene = Counter(g['gene'] for g in gt)
    print(f"  By gene: {dict(by_gene)}")
    by_mech = Counter(g['mech'] for g in gt)
    print(f"  By mech: {dict(by_mech)}")

    dfs = []
    for f in PLM_FILES:
        try: dfs.append(pd.read_csv(f))
        except: pass
    plm = pd.concat(dfs, ignore_index=True).drop_duplicates(['gene','protein_change'])
    plm_idx = plm.set_index(['gene','protein_change'])

    rows = []
    for v in gt:
        gene = v['gene']
        pc = parse_aa(v['variant'])
        try:
            er = plm_idx.loc[(gene, pc)]
        except KeyError:
            continue
        if isinstance(er, pd.DataFrame): er = er.iloc[0]
        mech_scores = {
            "LoF": er.plm_mech_LOF,
            "DN": er.plm_mech_DN,
            "trafficking": er.plm_mech_trafficking,
            "transport_LOF": er.plm_mech_transport_LOF,
        }
        plm_top = max(mech_scores, key=mech_scores.get)

        gt_mech = v['mech']
        if gt_mech == "WT-like":
            agree = "WT-like control"
        else:
            if plm_top == gt_mech:
                agree = "yes"
            elif gt_mech in ("trafficking", "transport_LOF") and plm_top in ("trafficking", "transport_LOF"):
                agree = "partial (other SLC26A4-mech)"
            elif gt_mech == "LoF" and plm_top == "DN":
                agree = "partial (LoF/DN ambiguity)"
            elif gt_mech == "DN" and plm_top == "LoF":
                agree = "partial (LoF/DN ambiguity)"
            else:
                agree = "no"

        rows.append({
            "gene": gene, "variant": v['variant'],
            "gt_mech": gt_mech,
            "plm_top": plm_top,
            "plm_LoF": round(er.plm_mech_LOF, 3),
            "plm_DN": round(er.plm_mech_DN, 3),
            "plm_traf": round(er.plm_mech_trafficking, 3),
            "plm_trans": round(er.plm_mech_transport_LOF, 3),
            "agree": agree,
            "source": v.get('source', ''),
        })

    df = pd.DataFrame(rows)
    print(f"\nMatched in PLM predictions: N={len(df)}/{len(gt)}")
    print(f"\n=== Confusion matrix (gt mech × plm top) ===")
    cm = pd.crosstab(df.gt_mech, df.plm_top, margins=True)
    print(cm)

    print(f"\n=== Per-class accuracy ===")
    for gm in ['LoF', 'DN', 'trafficking', 'transport_LOF', 'WT-like']:
        sub = df[df.gt_mech == gm]
        if len(sub) == 0: continue
        if gm == "WT-like":
            print(f"  {gm} (n={len(sub)}): predictions {dict(Counter(sub.plm_top))}")
        else:
            correct = (sub.plm_top == gm).sum()
            print(f"  {gm} (n={len(sub)}): {correct}/{len(sub)} = {100*correct/len(sub):.1f}%")

    print(f"\n=== Per-gene accuracy ===")
    for gene in df.gene.unique():
        sub = df[df.gene == gene]
        non_wt = sub[sub.gt_mech != "WT-like"]
        if len(non_wt) == 0:
            continue
        correct = (non_wt.plm_top == non_wt.gt_mech).sum()
        partial = ((non_wt.gt_mech == "LoF") & (non_wt.plm_top == "DN")).sum() + \
                  ((non_wt.gt_mech == "DN") & (non_wt.plm_top == "LoF")).sum() + \
                  ((non_wt.gt_mech.isin(["trafficking","transport_LOF"])) & (non_wt.plm_top.isin(["trafficking","transport_LOF"])) & (non_wt.plm_top != non_wt.gt_mech)).sum()
        print(f"  {gene} (n={len(non_wt)}): exact {correct}/{len(non_wt)} = {100*correct/max(1,len(non_wt)):.1f}%, partial {partial}")

    print(f"\n=== Overall agreement ===")
    print(df.agree.value_counts().to_string())
    yes = (df.agree == "yes").sum()
    partial = df.agree.str.startswith("partial").sum()
    no = (df.agree == "no").sum()
    n_non_wt = len(df[df.gt_mech != "WT-like"])
    print(f"\nyes (exact mech match): {yes}/{n_non_wt} = {100*yes/max(1,n_non_wt):.1f}%")
    print(f"yes + partial: {(yes+partial)}/{n_non_wt} = {100*(yes+partial)/max(1,n_non_wt):.1f}%")
    print(f"no: {no}/{n_non_wt} = {100*no/max(1,n_non_wt):.1f}%")

    df.to_csv("/tmp/multigene_mech_plm.csv", index=False)


if __name__ == "__main__":
    main()
