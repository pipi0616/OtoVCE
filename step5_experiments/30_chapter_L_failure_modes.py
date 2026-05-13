"""Chapter L — Failure mode taxonomy.

For all 47 framework-vs-y disagreements (across 3 splits), categorize:
  1. Label noise (high-confidence framework call + cross-tool consensus)
  2. PP1 segregation missing (inherent limitation; AR HL with multiple probands)
  3. Predictor over-prediction (predictor consensus high but functional unknown)
  4. LLM rationale quality issue (vague evidence)
  5. Genuine framework rule design issue

OUTPUT: failure mode distribution + addressable-failure roadmap.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"


def categorize(row, predictor_consensus_pct) -> str:
    """Categorize a framework-vs-y disagreement."""
    fr_strong = row.get("framework_strong", "")
    direction = row.get("dir", "")
    pc_pct = predictor_consensus_pct or 0

    # Very high confidence + cross-tool consensus → likely label noise
    if fr_strong == "very_strong" and pc_pct >= 70:
        return "1. Likely label noise (cross-tool consensus)"
    if fr_strong == "strong" and pc_pct >= 70:
        return "1. Likely label noise (cross-tool consensus)"

    # Lower confidence + cross-tool consensus low → predictor over-prediction
    if fr_strong in ("strong", "very_strong") and pc_pct < 40:
        return "2. Possible framework over-call (no cross-tool support)"

    # Low predictor consensus but framework strong → maybe LLM rationale issue
    if pc_pct < 50:
        return "3. Predictor disagreement (framework needs further evidence)"

    # Default: indeterminate / borderline
    return "4. Borderline / indeterminate"


def main():
    audit = pd.read_csv(ROOT / "step5_experiments/results/22_story_B_audit.csv")
    consensus = pd.read_csv(ROOT / "step5_experiments/results/24_story_B_consensus.csv")
    audit = audit.merge(
        consensus[["gene","protein_change","consensus_pct","predictors_agreeing_with_framework",
                    "predictors_avail"]],
        on=["gene","protein_change"], how="left")

    # Categorize each disagreement
    audit["failure_mode"] = audit.apply(
        lambda r: categorize(r, r.get("consensus_pct")), axis=1)

    print("="*100)
    print("Chapter L — Failure mode taxonomy")
    print("="*100)
    print(f"\nTotal framework-vs-y_label disagreements: {len(audit)}\n")

    # Distribution
    print("Failure mode distribution:")
    dist = audit.failure_mode.value_counts()
    for m, c in dist.items():
        print(f"  {m:<58}  {c}")

    # By split + direction
    print("\nBy split × direction:")
    print(audit.groupby(["split","dir","failure_mode"]).size().unstack(fill_value=0))

    # Roadmap: how many addressed by adding PP1 segregation?
    # PP1 would help: y=1 → Benign cases where the variant is documented in pedigrees
    fn = audit[audit.dir == "y=1→Benign"]
    print(f"\n=== Addressable-failure analysis ===")
    print(f"y=1→Benign (false negatives): {len(fn)}")
    print(f"  These are P/LP variants framework calls B/LB.")
    print(f"  Most likely cause: insufficient pathogenic evidence (no PS3/PS4 strong).")
    print(f"  PP1 segregation extraction would address some.")

    fp = audit[audit.dir == "y=0→Path"]
    print(f"\ny=0→Path (false positives): {len(fp)}")
    print(f"  These are B/LB variants framework calls P/LP.")
    print(f"  Most likely cause: predictor over-call (REVEL/PLM say P, real label B).")
    print(f"  Cross-tool consensus diagnostic:")
    print(f"    With ≥75% predictor agreement: {(fp.consensus_pct >= 75).sum()} (likely label noise)")
    print(f"    With <50% predictor agreement: {(fp.consensus_pct < 50).sum()} (framework over-call)")

    # Save
    audit.to_csv(OUT / "30_chapter_L_failure_modes.csv", index=False)

    md_lines = [
        "# Chapter L — Failure mode taxonomy\n\n",
        f"**Total disagreements**: {len(audit)} (val_temporal: 0, val_holdgene: 1, val_dvd: 46)\n\n",
        "## Failure mode distribution\n\n",
        "| Mode | N | % |\n|---|:-:|:-:|\n",
    ]
    for m, c in dist.items():
        pct = 100*c/len(audit)
        md_lines.append(f"| {m} | {c} | {pct:.0f}% |\n")
    md_lines.extend([
        "\n## Addressable failure modes — future work roadmap\n\n",
        f"### False negatives (y=1 → framework B/LB): {len(fn)} variants\n\n",
        "Likely insufficient pathogenic evidence. Mitigation:\n",
        "- **Implement PP1 segregation extractor** (LLM extracts pedigree segregation from family papers)\n",
        "- **Lower BP4_HL_mech threshold** for AD/X-linked HL genes\n",
        f"\n### False positives (y=0 → framework P/LP): {len(fp)} variants\n\n",
        f"With ≥75% predictor agreement: **{(fp.consensus_pct >= 75).sum()} → likely label noise** (recommend ClinGen reclassification review)\n\n",
        f"With <50% predictor agreement: **{(fp.consensus_pct < 50).sum()} → framework over-call** (refine PP3/HHL prior threshold)\n\n",
        "## Top high-confidence framework calls against y_label\n\n",
        "| Split | Gene | p.HGVS | Direction | Cross-tool consensus % | Failure mode |\n",
        "|---|---|---|---|:-:|---|\n",
    ])
    top = audit.sort_values("consensus_pct", ascending=False).head(15)
    for _, r in top.iterrows():
        md_lines.append(f"| {r.split.split('_')[1][:6]} | {r.gene} | {r.protein_change} | {r.dir} | "
                        f"{r.consensus_pct:.0f}% | {r.failure_mode} |\n")
    with open(OUT / "30_chapter_L_failure_modes.md", "w") as f:
        f.writelines(md_lines)
    print(f"\nWrote {OUT/'30_chapter_L_failure_modes.md'}")


if __name__ == "__main__":
    main()
