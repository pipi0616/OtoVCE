"""Candidate A — VUS triage scoring.

For every step2-VUS variant in val_temporal_extended:
  - gap_to_LP = 6 - net_pts_step2  (points needed to cross LP threshold)
  - bottleneck = what evidence type would lift it to LP cheapest
  - actionable: "needs PS3 moderate" / "needs PS4 supporting" / etc.

Output ranked priority list for clinical lab follow-up.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"

STR_PTS = {"very_strong":8,"strong":4,"moderate":2,"supporting":1,"none":0}

def main():
    df = pd.read_csv(ROOT / "step3_llm/outputs/aggregated_val_temporal_extended.csv")
    df = df[df.y.notna()].copy()
    vus = df[df.preliminary_class == "VUS"].copy()
    print(f"VUS at step2 on val_temporal_extended: {len(vus)}")

    # Bottleneck analysis
    vus["gap_to_LP"] = 6 - vus.net_pts
    vus["gap_to_P"] = 10 - vus.net_pts

    # Which rules NOT fired could lift it
    rule_strength_cols = [c for c in vus.columns if c.endswith("_strength")
                          and c.split("_strength")[0] not in ["BS3_t2","PS3_t2","PS4_t2"]]
    not_fired = []
    for _, r in vus.iterrows():
        unfired = []
        for c in rule_strength_cols:
            rule = c.replace("_strength","")
            if str(r[c]) == "none":
                unfired.append(rule)
        not_fired.append(",".join(unfired[:5]))
    vus["unfired_top5"] = not_fired

    # Suggest minimum evidence to upgrade
    def suggest(row):
        gap = row.gap_to_LP
        if gap <= 0: return "already LP/P"
        if gap == 1: return "PS3/BS3/PS4 supporting (any 1 supp)"
        if gap == 2: return "PS3 moderate or PS4 moderate"
        if gap == 4: return "PS3 strong or PS4 strong (require functional assay)"
        if gap >= 6: return "Multiple strong rules needed; deep curation"
        return f"+{gap} pts needed"
    vus["actionable"] = vus.apply(suggest, axis=1)

    # Distribution
    print("\n=== Gap-to-LP distribution among VUS ===")
    print(vus.gap_to_LP.value_counts().sort_index())
    print(f"\n=== Top actionable suggestions ===")
    print(vus.actionable.value_counts())

    # Triage priority: low gap + high y=1 hint (e.g. PP3 fired, PLM concordant)
    # Since we don't have y for production use, use proxy signals:
    pp3_fired = vus.PP3_fired.fillna(False).astype(bool)
    pp4_hl_fired = vus.PP4_HL_mech_fired.fillna(False).astype(bool)
    plm_supp_fired = vus.PP_PLM_supporting_fired.fillna(False).astype(bool)
    vus["pathogenic_signals"] = (pp3_fired.astype(int) + pp4_hl_fired.astype(int)
                                  + plm_supp_fired.astype(int))
    # Triage priority: smallest gap with most pathogenic signals
    vus["triage_score"] = -vus.gap_to_LP * 10 + vus.pathogenic_signals * 5 + vus.p_post_step3

    print(f"\n=== Top 20 triage-priority VUS ===")
    top = vus.nlargest(20, "triage_score")[
        ["gene","protein_change","y","net_pts","gap_to_LP","actionable","pathogenic_signals","p_post_step3"]]
    print(top.to_string())

    # How many VUS would be "rescuable" with just supporting evidence?
    rescuable_supp = (vus.gap_to_LP == 1).sum()
    rescuable_mod  = ((vus.gap_to_LP <= 2) & (vus.gap_to_LP > 0)).sum()
    rescuable_strong = ((vus.gap_to_LP <= 4) & (vus.gap_to_LP > 0)).sum()
    print(f"\n=== Rescuability ===")
    print(f"  Need 1 supporting:  {rescuable_supp} VUS ({100*rescuable_supp/len(vus):.0f}%)")
    print(f"  Need ≤moderate:     {rescuable_mod} VUS ({100*rescuable_mod/len(vus):.0f}%)")
    print(f"  Need ≤strong:       {rescuable_strong} VUS ({100*rescuable_strong/len(vus):.0f}%)")

    # Among y=1 VUS specifically (these SHOULD be rescuable)
    y1_vus = vus[vus.y == 1]
    print(f"\n=== Among y=1 VUS (N={len(y1_vus)}, the ones we need to rescue) ===")
    print(f"  Need 1 supporting:  {(y1_vus.gap_to_LP == 1).sum()} ({100*(y1_vus.gap_to_LP == 1).sum()/max(1,len(y1_vus)):.0f}%)")
    print(f"  Need ≤moderate:     {((y1_vus.gap_to_LP <= 2) & (y1_vus.gap_to_LP > 0)).sum()} ({100*((y1_vus.gap_to_LP <= 2) & (y1_vus.gap_to_LP > 0)).sum()/max(1,len(y1_vus)):.0f}%)")
    print(f"  Need ≤strong:       {((y1_vus.gap_to_LP <= 4) & (y1_vus.gap_to_LP > 0)).sum()} ({100*((y1_vus.gap_to_LP <= 4) & (y1_vus.gap_to_LP > 0)).sum()/max(1,len(y1_vus)):.0f}%)")

    vus.to_csv(OUT / "15_triage_val_temporal.csv", index=False)
    print(f"\nWrote {OUT/'15_triage_val_temporal.csv'} ({len(vus)} VUS)")

if __name__ == "__main__":
    main()
