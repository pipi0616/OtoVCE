"""Story A — VUS Triage Scoring across all 3 splits.

For each step2-VUS variant in each split:
  - gap_to_LP = 6 - net_pts
  - bottleneck rule (which evidence type closest to filling gap)
  - actionable suggestion ("needs PS3 supporting" etc.)
  - triage priority score

Output ranked actionable VUS list per split.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"


def actionable(gap):
    if gap <= 0: return "already LP/P"
    if gap == 1: return "1 PS3/BS3/PS4 supporting"
    if gap == 2: return "PS3 moderate or PS4 moderate"
    if gap == 3: return "PS3 mod + 1 supp, or 1 PS3 mod + 1 BS3"
    if gap == 4: return "PS3 strong (functional assay)"
    if gap == 5: return "PS3 strong + 1 supporting"
    if gap >= 6: return f"≥{gap} pts needed (deep curation, multiple strong)"
    return f"+{gap} pts"


def main():
    all_vus = []
    summary = []
    for split in ["val_temporal_extended","val_holdgene_otof","val_dvd_strong"]:
        df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        df = df[df.y.notna()].copy()
        vus = df[df.preliminary_class == "VUS"].copy()
        vus["split"] = split
        vus["gap_to_LP"] = (6 - vus.net_pts).clip(lower=0)
        vus["actionable"] = vus.gap_to_LP.apply(actionable)
        # pathogenic-direction signals (rule firing as proxy)
        for col in ["PP3_fired","PP4_HL_mech_fired","PP_PLM_supporting_fired","PM1_fired","PM5_fired"]:
            if col not in vus.columns: vus[col] = False
        vus["P_signals"] = (vus.PP3_fired.astype(bool).astype(int) +
                             vus.PP4_HL_mech_fired.astype(bool).astype(int) +
                             vus.PP_PLM_supporting_fired.astype(bool).astype(int) +
                             vus.PM1_fired.astype(bool).astype(int) +
                             vus.PM5_fired.astype(bool).astype(int))
        # Triage score: small gap + many P signals + high p_post
        vus["triage_score"] = -vus.gap_to_LP * 100 + vus.P_signals * 10 + vus.p_post_step3 * 1
        all_vus.append(vus)

        # Per-split rescuability stats
        n = len(vus)
        n_y1 = (vus.y == 1).sum()
        easy = (vus.gap_to_LP == 1).sum()
        feasible = ((vus.gap_to_LP <= 2) & (vus.gap_to_LP > 0)).sum()
        deep = ((vus.gap_to_LP >= 5)).sum()
        easy_y1 = ((vus.y == 1) & (vus.gap_to_LP == 1)).sum()
        feasible_y1 = ((vus.y == 1) & (vus.gap_to_LP <= 2) & (vus.gap_to_LP > 0)).sum()
        summary.append({
            "split": split, "VUS_total": n, "VUS_y=1": int(n_y1),
            "easy_rescue (1 supp)": easy,
            "easy_rescue_y=1": int(easy_y1),
            "feasible (≤moderate)": feasible,
            "feasible_y=1": int(feasible_y1),
            "deep_curation (≥5 pts)": deep,
        })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT / "21_triage_summary.csv", index=False)
    print("=== VUS Triage Summary across 3 splits ===")
    print(summary_df.to_string(index=False))

    # Top-30 priority list per split
    md = ["# Story A — VUS Triage Scoring\n\n"]
    md.append(summary_df.to_markdown(index=False))
    md.append("\n\n")
    full = pd.concat(all_vus, ignore_index=True)
    full.to_csv(OUT / "21_triage_full.csv", index=False)
    md.append(f"\n*Full list*: `21_triage_full.csv` ({len(full)} VUS).\n\n")

    for split in ["val_temporal_extended","val_holdgene_otof","val_dvd_strong"]:
        sub = full[full.split == split].nlargest(15, "triage_score")
        md.append(f"\n## Top 15 priority VUS — {split}\n\n")
        md.append("| Gene | p.HGVS | y | net_pts | gap | actionable | P_signals | p_post |\n")
        md.append("|---|---|:-:|:-:|:-:|---|:-:|:-:|\n")
        for _, r in sub.iterrows():
            md.append(f"| {r.gene} | {r.protein_change} | {int(r.y)} | {int(r.net_pts)} | "
                      f"{int(r.gap_to_LP)} | {r.actionable} | {int(r.P_signals)} | "
                      f"{r.p_post_step3:.3f} |\n")

    with open(OUT / "21_story_A_triage.md", "w") as f:
        f.writelines(md)
    print(f"\nWrote {OUT/'21_story_A_triage.md'}")


if __name__ == "__main__":
    main()
