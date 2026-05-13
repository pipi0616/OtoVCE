"""Run HHL-PLM (phase4v3 delta_mt) inference on full KCNQ4 MAVE set.

Builds a route2-format feature CSV for all 4085 KCNQ4 SNVs in
val_mave_kcnq4, runs the trained delta_mt checkpoint, and saves
per-variant predictions alongside the MAVE score.

Inputs:
  - step1_enrich/inputs/hearing_data/splits/val_mave_kcnq4.csv
  - data/cache/enriched_val_mave_kcnq4_with_clean_predictors.parquet
    (step 1.6 v2 output with REVEL/CADD/AlphaMissense via dbNSFP)
  - hearing/data/features/gene_idx_lookup.csv
  - hearing/data/features/gene_constraint.csv
  - hearing/data/features/gene_sequences.csv
  - hearing/data/structures/KCNQ4/AF-P56696-F1-model_v4.pdb (pLDDT)
  - hearing/phase4v3_results/checkpoints/phase4v3_delta_mt_best.pt
  - hearing/data/features/train_route2.csv  (TRAIN medians for imputation)

Output:
  - analysis/mave_kcnq4/preds_kcnq4_full.csv
    columns: gene, protein_change, aa_pos, mave_score, plm_pred_pb,
             cadd, revel, am_rankscore, plddt, ...
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HEARING = Path("/Users/pipi/Projects/QAFI_Paper/hearing")
AGENT = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent")
sys.path.insert(0, str(HEARING / "pipeline" / "3_train"))

CKPT = HEARING / "phase4v3_results" / "checkpoints" / "phase4v3_delta_mt_best.pt"
MAVE_CSV = AGENT / "step1_enrich/inputs/hearing_data/splits/val_mave_kcnq4.csv"
ENRICHED = AGENT / "data/cache/enriched_val_mave_kcnq4_with_clean_predictors.parquet"
GENE_IDX = HEARING / "data/features/gene_idx_lookup.csv"
GENE_CONSTR = HEARING / "data/features/gene_constraint.csv"
TRAIN_ROUTE2 = HEARING / "data/features/train_route2.csv"
PDB = HEARING / "data/structures/KCNQ4/AF-P56696-F1-model_v4.pdb"
OUT_DIR = AGENT / "analysis/mave_kcnq4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PRED = OUT_DIR / "preds_kcnq4_full.csv"


def parse_pdb_plddt(pdb_path: Path) -> dict[int, float]:
    plddt: dict[int, float] = {}
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") and " CA " in line:
                try:
                    res_num = int(line[22:26].strip())
                    b_factor = float(line[60:66].strip())
                    plddt[res_num] = b_factor
                except Exception:
                    continue
    return plddt


def build_route2() -> pd.DataFrame:
    """Build a route2-format DataFrame for all 4085 KCNQ4 MAVE SNVs.

    Imputation: TRAIN medians for cadd/revel/am_rankscore/plddt; 0 for
    gnomad_af. revel_missing / gnomad_af_missing flags reflect raw NA
    pre-imputation.
    """
    mave = pd.read_csv(MAVE_CSV)
    enriched = pd.read_parquet(ENRICHED)

    # Use the dbNSFP-sourced columns from step 1.6 v2 (not final_*, which
    # only fire for ClinVar-id variants). Fallback to step-1.1 final_* if
    # the new col is null (defensive).
    enriched = enriched.copy()
    enriched["cadd_raw"] = enriched["mv_cadd_phred_full"]
    enriched["revel_raw"] = enriched["mv_revel_score_full"]
    enriched["am_raw"] = enriched["mv_am_rank_full"]
    # gnomad_af: step 1.1 only filled mv_gnomad_af for ClinVar variants
    enriched["gnomad_af_raw"] = enriched.get("mv_gnomad_af", pd.Series(np.nan, index=enriched.index))
    if "final_gnomad_af" in enriched.columns:
        enriched["gnomad_af_raw"] = enriched["gnomad_af_raw"].combine_first(enriched["final_gnomad_af"])

    keep = ["gene", "protein_change", "aa_pos",
            "cadd_raw", "revel_raw", "am_raw", "gnomad_af_raw"]
    df = mave.merge(enriched[keep], on=["gene", "protein_change", "aa_pos"], how="left")

    # constants for KCNQ4
    gi = pd.read_csv(GENE_IDX)
    kcnq4_idx = int(gi[gi.gene == "KCNQ4"].gene_idx.iloc[0])
    constr = pd.read_csv(GENE_CONSTR)
    kcnq4_constr = constr[constr.gene == "KCNQ4"].iloc[0]

    df["gene_idx"] = kcnq4_idx
    df["missense_z"] = float(kcnq4_constr.missense_z)
    df["loeuf_v4"] = float(kcnq4_constr.loeuf_v4)

    # pLDDT per residue
    plddt_map = parse_pdb_plddt(PDB)
    df["plddt_raw"] = df.aa_pos.map(plddt_map)

    # Train medians (recovered from train_route2 — values where revel_missing=0 are real)
    tr = pd.read_csv(TRAIN_ROUTE2)
    train_med = {
        "cadd": float(tr.cadd.median()),  # train cadd has no missing flag
        "revel": float(tr[tr.revel_missing == 0].revel.median()),
        "am_rankscore": float(tr.am_rankscore.median()),
        "plddt": float(tr.plddt.median()),
    }

    # NA → flags + impute
    df["gnomad_af_missing"] = df.gnomad_af_raw.isna().astype(int)
    df["revel_missing"] = df.revel_raw.isna().astype(int)
    df["gnomad_af"] = df.gnomad_af_raw.fillna(0.0).astype(float)
    df["cadd"] = df.cadd_raw.fillna(train_med["cadd"]).astype(float)
    df["revel"] = df.revel_raw.fillna(train_med["revel"]).astype(float)
    df["am_rankscore"] = df.am_raw.fillna(train_med["am_rankscore"]).astype(float)
    df["plddt"] = df.plddt_raw.fillna(train_med["plddt"]).astype(float)

    if "y" not in df.columns:
        df["y"] = np.nan

    print(f"[route2] built {len(df)} rows for KCNQ4")
    print(f"  raw NA counts:")
    for c in ["cadd_raw", "revel_raw", "am_raw", "gnomad_af_raw", "plddt_raw"]:
        print(f"    {c}: {df[c].isna().sum()}/{len(df)}")
    print(f"  train medians used: {train_med}")
    return df


def run_inference(route2_df: pd.DataFrame) -> pd.DataFrame:
    # Import the v3 training module (sets up FEATS, model, dataset, etc.)
    # We need to monkey-patch its `splits` dict to include val_mave_kcnq4
    # before importing or before constructing the dataset.
    from importlib import import_module

    # Patch: drop the train-fit StandardScaler call's hard dependency on
    # 'val_mave_kcnq4' being in splits at import time. Instead we import,
    # then build a dataset for our split using its MultiTaskDataset class.
    mod = import_module("42_phase4_v3")

    # Build a dataset from our route2 df (mod expects same column schema)
    # Use the delta_mt config (window_half=32, use_delta_embedding=True)
    cfg_mt = mod.CONFIGS["delta_mt"]

    # Apply train scaler from mod (already fitted on train)
    feats = mod.FEATS
    df_scaled = route2_df.copy()
    df_scaled[feats] = mod.feat_scaler.transform(df_scaled[feats].values)

    # Construct dataset
    ds = mod.MultiTaskDataset(df_scaled, cfg_mt)
    print(f"[dataset] {len(ds)} rows ready (after window filtering)")

    tokenizer = mod.AutoTokenizer.from_pretrained(cfg_mt.plm_name)
    collate = mod.make_collate(tokenizer)
    loader = DataLoader(ds, batch_size=cfg_mt.batch_eval, shuffle=False,
                        collate_fn=collate, num_workers=0)

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"[device] {device}")

    model = mod.HHLModelV3(cfg_mt).to(device)
    state = torch.load(CKPT, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[ckpt] loaded; missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    gi_lookup = pd.read_csv(GENE_IDX)
    gene_to_idx_inv = dict(zip(gi_lookup["gene_idx"].astype(int),
                                gi_lookup["gene"].astype(str)))

    all_pa, all_idx = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            out_a, _, _, _ = model(
                batch["wt_ids"], batch["wt_mask"],
                batch["mut_ids"], batch["mut_mask"],
                batch["rel_pos"], batch["hand"], batch["gidx"],
                training_dropout=False,
                gene_to_idx_inv=gene_to_idx_inv,
                aa_pos_list=batch["aa_pos"].tolist(),
            )
            all_pa.append(torch.sigmoid(out_a.float()).cpu().numpy())
            all_idx.append(batch["row_idx"].cpu().numpy())
    pa = np.concatenate(all_pa)
    idx = np.concatenate(all_idx)

    # Stitch back
    df_out = route2_df.iloc[idx].copy()
    df_out["plm_pred_pb"] = pa
    return df_out


if __name__ == "__main__":
    print("=" * 70)
    print("KCNQ4 MAVE — full HHL-PLM inference (phase4v3 delta_mt)")
    print("=" * 70)
    if not ENRICHED.exists():
        print(f"[error] step 1.6 v2 not yet complete; missing {ENRICHED}")
        sys.exit(1)

    route2 = build_route2()
    preds = run_inference(route2)
    # mave_score already merged in build_route2 (mave is the LHS); no extra merge needed

    cols_keep = ["gene", "protein_change", "aa_pos", "mave_score",
                 "plm_pred_pb", "cadd_raw", "revel_raw", "am_raw",
                 "plddt_raw", "gnomad_af_raw"]
    preds[cols_keep].to_csv(OUT_PRED, index=False)
    print(f"\n[saved] {OUT_PRED}  ({len(preds)} rows)")

    # Quick correlation report
    from scipy.stats import spearmanr
    print("\n=== Spearman vs MAVE (full 4085) ===")
    for col, label in [("plm_pred_pb", "HHL-PLM (yours)"),
                       ("cadd_raw", "CADD"),
                       ("revel_raw", "REVEL"),
                       ("am_raw", "AlphaMissense rank")]:
        sub = preds[preds[col].notna() & preds.mave_score.notna()]
        rho, p = spearmanr(sub[col], sub.mave_score)
        print(f"  {label:25s}  n={len(sub):4d}  rho={rho:+.3f}  p={p:.2e}")
