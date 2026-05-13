"""Validate AAV-OTOF therapy candidacy ranking against published trial
inclusion criteria.

FDA-approved Otarmeni (Akouos AK-OTOF) inclusion criteria:
  - Biallelic OTOF P/LP variants
  - Severe-to-profound sensorineural HL (PTA > 70 dB; profound > 90 dB)
  - LoF mechanism (gene replacement requires absent / non-functional OTOF)

Our framework's OTOF candidate output (val_holdgene_otof N=205, of which
113 y=1):
  - LP/P call from rule + HHL prior + LLM
  - Mechanism prediction (PLM mech head)
  - Severity prediction (PLM dB-gain head)

Validation: of the 113 y=1 OTOF candidates, count how many simultaneously
meet:
  (a) classified LP/P
  (b) PLM mechanism = LoF (eligible for AAV replacement)
  (c) PLM dB-gain predicts severe-to-profound (ordinal >=3)
"""
from __future__ import annotations
from pathlib import Path

import pandas as pd

CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")


def main():
    en = pd.read_parquet(
        CACHE / "enriched_val_holdgene_otof_with_hhl_and_clean_predictors.parquet"
    )
    v3 = pd.read_parquet(
        CACHE / "agent_run_val_holdgene_otof_205_mech_aware_v2_v3_pp3_active.parquet"
    )

    # Merge predictions onto enriched (drop y from one side first)
    pred = v3[['gene','protein_change','y','cls_with_pp3_with_llm','net_with_pp3_with_llm']].copy()
    en2 = en.drop(columns=[c for c in ['y'] if c in en.columns])
    df = en2.merge(pred, on=['gene','protein_change'])
    df_y1 = df[df.y == 1].copy()
    print(f"Total OTOF y=1 variants: {len(df_y1)}")

    # AAV-OTOF eligibility criteria
    plp = ('Likely pathogenic', 'Pathogenic')
    df_y1['cls_LP_or_P'] = df_y1.cls_with_pp3_with_llm.isin(plp)
    df_y1['mech_LoF'] = df_y1.plm_mech_LOF >= 0.5
    df_y1['severity_high'] = df_y1.plm_dbgain_pred <= -0.05  # severe-to-profound
    df_y1['eligible_aav'] = df_y1.cls_LP_or_P & df_y1.mech_LoF & df_y1.severity_high

    print(f"\nCriterion-by-criterion match on y=1 OTOF variants:")
    print(f"  (a) classified LP/P: {df_y1.cls_LP_or_P.sum()}/{len(df_y1)} = {100*df_y1.cls_LP_or_P.sum()/len(df_y1):.1f}%")
    print(f"  (b) PLM mech LoF >= 0.5: {df_y1.mech_LoF.sum()}/{len(df_y1)} = {100*df_y1.mech_LoF.sum()/len(df_y1):.1f}%")
    print(f"  (c) PLM dB-gain <= -0.05 (severe-profound): {df_y1.severity_high.sum()}/{len(df_y1)} = {100*df_y1.severity_high.sum()/len(df_y1):.1f}%")
    print(f"\n  ALL THREE (AAV-OTOF eligible): {df_y1.eligible_aav.sum()}/{len(df_y1)} = {100*df_y1.eligible_aav.sum()/len(df_y1):.1f}%")

    # Top 20 by joint score = pathogenicity * mech_LoF * severity (negative)
    df_y1['joint_score'] = (df_y1.plm_pred_pb *
                              df_y1.plm_mech_LOF *
                              (-df_y1.plm_dbgain_pred).clip(lower=0))
    top20 = df_y1.nlargest(20, 'joint_score')[['gene', 'protein_change', 'consequence',
                                                'cls_with_pp3_with_llm', 'plm_pred_pb',
                                                'plm_mech_LOF', 'plm_dbgain_pred',
                                                'eligible_aav', 'joint_score']]
    print(f"\n=== Top 20 AAV-OTOF candidates by joint score ===")
    print(top20.to_string())

    # FP analysis: of 92 y=0 OTOF, how many satisfy AAV criteria (false-eligibility)?
    df_y0 = df[df.y == 0].copy()
    df_y0['cls_LP_or_P'] = df_y0.cls_with_pp3_with_llm.isin(plp)
    df_y0['mech_LoF'] = df_y0.plm_mech_LOF >= 0.5
    df_y0['severity_high'] = df_y0.plm_dbgain_pred <= -0.05
    df_y0['eligible_aav'] = df_y0.cls_LP_or_P & df_y0.mech_LoF & df_y0.severity_high
    print(f"\nFalse-eligibility on y=0 OTOF (variants we'd wrongly enroll):")
    print(f"  ALL THREE: {df_y0.eligible_aav.sum()}/{len(df_y0)} = {100*df_y0.eligible_aav.sum()/len(df_y0):.1f}%")
    if df_y0.eligible_aav.sum() > 0:
        print(df_y0[df_y0.eligible_aav][['gene','protein_change','cls_with_pp3_with_llm','plm_pred_pb','plm_mech_LOF','plm_dbgain_pred']].to_string())

    df_y1.to_csv("/tmp/aav_otof_candidates.csv", index=False)


if __name__ == "__main__":
    main()
