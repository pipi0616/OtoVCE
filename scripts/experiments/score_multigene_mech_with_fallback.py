"""Score the multi-gene mechanism ground truth (N=120) with the new
structural / position-aware fallback layer.

Compares:
  (A) PLM head alone (baseline)
  (B) PLM head + structural fallback (new)
"""
import json
import re
import sys
from pathlib import Path
from collections import Counter

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agent.mechanism_post_process import predict_mechanism_with_fallback

PLM_FILES = [
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_V1_otof.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_V2_temporal.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_V3_dvd_full.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_V3_dvd_strong.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_train.csv',
    '/Users/pipi/Projects/QAFI_Paper/hearing/phase4v3_results/preds/phase4v3_delta_mt_preds_vus_pool.csv',
]


def parse_aa(short_pc: str) -> str:
    aa_map = {'A':'Ala','R':'Arg','N':'Asn','D':'Asp','C':'Cys','E':'Glu',
              'Q':'Gln','G':'Gly','H':'His','I':'Ile','L':'Leu','K':'Lys',
              'M':'Met','F':'Phe','P':'Pro','S':'Ser','T':'Thr','W':'Trp',
              'Y':'Tyr','V':'Val'}
    m = re.match(r"([A-Z])(\d+)([A-Z])$", short_pc)
    if m:
        return f"{aa_map[m.group(1)]}{m.group(2)}{aa_map[m.group(3)]}"
    return short_pc


def main():
    gt = json.loads(Path("/tmp/multigene_mech_ground_truth.json").read_text())['variants']
    dfs = []
    for f in PLM_FILES:
        try: dfs.append(pd.read_csv(f))
        except: pass
    plm = pd.concat(dfs, ignore_index=True).drop_duplicates(['gene','protein_change'])
    plm_idx = plm.set_index(['gene','protein_change'])

    results = []
    for v in gt:
        gene = v['gene']
        pc = parse_aa(v['variant'])
        try:
            er = plm_idx.loc[(gene, pc)]
        except KeyError:
            continue
        if isinstance(er, pd.DataFrame): er = er.iloc[0]

        plm_LoF = er.plm_mech_LOF
        plm_DN = er.plm_mech_DN
        plm_traf = er.plm_mech_trafficking
        plm_trans = er.plm_mech_transport_LOF

        # PLM-alone baseline
        mech_scores = {"LoF": plm_LoF, "DN": plm_DN, "trafficking": plm_traf,
                       "transport_LOF": plm_trans}
        plm_top = max(mech_scores, key=mech_scores.get)

        # PLM + structural fallback
        fb_class, fb_source, fb_conf = predict_mechanism_with_fallback(
            gene, pc, plm_LoF, plm_DN, plm_traf, plm_trans)

        results.append({
            "gene": gene, "variant": v['variant'],
            "gt_mech": v['mech'],
            "plm_top": plm_top,
            "fb_class": fb_class,
            "fb_source": fb_source,
            "fb_conf": fb_conf,
        })

    df = pd.DataFrame(results)
    print(f"Matched: N={len(df)}/{len(gt)}")
    print()

    # Compare PLM alone vs PLM+fallback
    non_wt = df[df.gt_mech != "WT-like"]

    plm_correct = (non_wt.plm_top == non_wt.gt_mech).sum()
    fb_correct = (non_wt.fb_class == non_wt.gt_mech).sum()
    n = len(non_wt)
    print(f"=== Mechanism class accuracy on N={n} non-WT-like ground truth ===")
    print(f"  PLM alone:           {plm_correct}/{n} = {100*plm_correct/n:.1f}%")
    print(f"  PLM + structural fallback: {fb_correct}/{n} = {100*fb_correct/n:.1f}%")
    print(f"  Improvement: +{fb_correct - plm_correct} cases = +{100*(fb_correct - plm_correct)/n:.1f} pp")

    # Per-class breakdown
    print(f"\n=== Per-class accuracy ===")
    for gm in ['LoF', 'DN', 'trafficking', 'transport_LOF']:
        sub = non_wt[non_wt.gt_mech == gm]
        if len(sub) == 0:
            continue
        plm_cor = (sub.plm_top == gm).sum()
        fb_cor = (sub.fb_class == gm).sum()
        print(f"  {gm:18s} (n={len(sub)}): PLM {plm_cor}/{len(sub)} = {100*plm_cor/len(sub):4.1f}% | "
              f"PLM+fallback {fb_cor}/{len(sub)} = {100*fb_cor/len(sub):4.1f}%")

    # Per-gene
    print(f"\n=== Per-gene improvement ===")
    for gene in non_wt.gene.unique():
        sub = non_wt[non_wt.gene == gene]
        plm_cor = (sub.plm_top == sub.gt_mech).sum()
        fb_cor = (sub.fb_class == sub.gt_mech).sum()
        if fb_cor != plm_cor:
            print(f"  {gene:10s} (n={len(sub):2d}): PLM {plm_cor:2d} → fallback {fb_cor:2d} (Δ +{fb_cor-plm_cor})")
        else:
            print(f"  {gene:10s} (n={len(sub):2d}): PLM {plm_cor:2d} = fallback {fb_cor:2d}")

    # Where did the fallback override the PLM?
    overrides = df[df.plm_top != df.fb_class]
    print(f"\n=== Fallback overrides PLM in {len(overrides)} cases ===")
    print(f"By fallback source:")
    print(overrides.fb_source.value_counts().to_string())

    df.to_csv("/tmp/multigene_mech_with_fallback.csv", index=False)


if __name__ == "__main__":
    main()
