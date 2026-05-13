"""Story B — Label-error detector with rule-level supporting evidence.

For each framework-vs-y disagreement, document:
  - Direction (y=0→path or y=1→benign)
  - Framework p_post
  - Which rules fired pushing the framework's call
  - Predictor consensus level
  - Suggested action: "submit to ClinGen for review"

Output ranked candidate mislabels.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"


def fired_rules_summary(row, direction_path: bool) -> str:
    """List rules whose firing supports framework's call."""
    if direction_path:
        # Framework says path: list pathogenic rules fired
        rule_cols_check = [
            ("PVS1", "very_strong"), ("PS1", "strong"), ("PM1", "moderate"),
            ("PM2_Supporting", "supporting"), ("PM5", "moderate"), ("PP3", "supporting"),
            ("PP4_HL_mech", None), ("PP_PLM_supporting", None),
            ("PS3_t1", None), ("PS3_t2", None), ("PS4_t2", None),
            ("PS4_DVD", None),
        ]
    else:
        # Framework says benign: list benign rules
        rule_cols_check = [
            ("BA1", "stand_alone"), ("BS1", "strong"), ("BS2", "strong"),
            ("BP4", "supporting"), ("BP4_HL_mech", None),
            ("BS3_t1", None), ("BS3_t2", None),
        ]
    fired = []
    for rule, _ in rule_cols_check:
        col = f"{rule}_strength"
        col_dvd = f"{rule}_strength" if rule == "PS4_DVD" else None
        s = row.get(col, "none") if col else None
        if s and str(s) not in ("none", "nan", ""):
            fired.append(f"{rule}({s})")
    return ", ".join(fired) if fired else "(none)"


def main():
    rows = []
    for split in ["val_temporal_extended","val_holdgene_otof","val_dvd_strong"]:
        df = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv")
        df = df[df.y.notna()].copy()
        is_p = df.final_class.isin(["Pathogenic","Likely pathogenic"])
        is_b = df.final_class.isin(["Benign","Likely benign"])
        fp = df[(df.y == 0) & is_p].copy(); fp["dir"] = "y=0→Path"
        fn = df[(df.y == 1) & is_b].copy(); fn["dir"] = "y=1→Benign"
        d = pd.concat([fp, fn], ignore_index=True)
        d["split"] = split
        # Confidence in framework's call
        d["confidence"] = (d.p_post_step3 - 0.5).abs() * 2

        # Fired rules supporting the call
        d["supporting_rules"] = [
            fired_rules_summary(r, direction_path=(r.dir.startswith("y=0")))
            for _, r in d.iterrows()
        ]
        d["framework_strong"] = d.p_post_step3.apply(
            lambda p: "very_strong" if p >= 0.95 or p <= 0.05 else
                      ("strong" if p >= 0.85 or p <= 0.15 else "moderate"))
        d["recommended_action"] = d.framework_strong.apply(
            lambda s: "submit to ClinGen reclassification review" if s == "very_strong"
            else ("flag for curator review" if s == "strong" else "lower priority"))
        rows.append(d)

    audit = pd.concat(rows, ignore_index=True).sort_values("confidence", ascending=False)
    summary = {
        "total_disagreements": len(audit),
        "very_strong_calls": (audit.framework_strong == "very_strong").sum(),
        "strong_calls": (audit.framework_strong == "strong").sum(),
        "y=0→Path (likely benign mislabel)": (audit.dir == "y=0→Path").sum(),
        "y=1→Benign (likely path mislabel)": (audit.dir == "y=1→Benign").sum(),
    }
    print("=== Story B summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n=== By split ===")
    print(audit.groupby(["split","framework_strong","dir"]).size().unstack(fill_value=0))

    # Save full
    out_cols = ["split","gene","protein_change","y","final_class","p_post_step3",
                "confidence","framework_strong","dir","supporting_rules",
                "recommended_action"]
    out_cols = [c for c in out_cols if c in audit.columns]
    audit[out_cols].to_csv(OUT / "22_story_B_audit.csv", index=False)

    # Top 30 highest-confidence
    md = ["# Story B — Label-error detector\n\n"]
    md.append("**Summary**:\n\n")
    for k, v in summary.items():
        md.append(f"- {k}: **{v}**\n")
    md.append("\n## Top 30 highest-confidence framework-vs-y disagreements\n\n")
    md.append("| Split | Gene | p.HGVS | y | Framework | p_post | dir | Supporting rules | Action |\n")
    md.append("|---|---|---|:-:|:-:|:-:|---|---|---|\n")
    for _, r in audit.head(30).iterrows():
        md.append(f"| {r.split.split('_')[1][:6]} | {r.gene} | {r.protein_change} | "
                  f"{int(r.y)} | {r.final_class} | {r.p_post_step3:.3f} | {r.dir} | "
                  f"{r.supporting_rules[:80]} | {r.recommended_action[:30]} |\n")
    with open(OUT / "22_story_B_audit.md", "w") as f:
        f.writelines(md)
    print(f"\nWrote {OUT/'22_story_B_audit.md'}")


if __name__ == "__main__":
    main()
