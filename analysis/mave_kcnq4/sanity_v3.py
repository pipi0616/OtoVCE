"""Sanity check: re-run the inference pipeline on the EXISTING V3_dvd_full
route2 features and compare with the saved old preds. Should be ~1.0
spearman if the pipeline reproduces training-time inference."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanr

HEARING = Path("/Users/pipi/Projects/QAFI_Paper/hearing")
sys.path.insert(0, str(HEARING / "pipeline" / "3_train"))

from importlib import import_module
mod = import_module("42_phase4_v3")

cfg_mt = mod.CONFIGS["delta_mt"]

# Use V3_dvd_full route2 directly (no rebuild)
df = pd.read_csv(HEARING / "data/features/V3_dvd_full_route2.csv")
df_kc = df[df.gene == "KCNQ4"].copy().reset_index(drop=True)
print(f"V3_dvd_full KCNQ4 rows: {len(df_kc)}")

# Apply scaler
feats = mod.FEATS
df_kc[feats] = mod.feat_scaler.transform(df_kc[feats].values)

ds = mod.MultiTaskDataset(df_kc, cfg_mt)
print(f"dataset: {len(ds)} rows")

tokenizer = mod.AutoTokenizer.from_pretrained(cfg_mt.plm_name)
collate = mod.make_collate(tokenizer)
loader = DataLoader(ds, batch_size=cfg_mt.batch_eval, shuffle=False,
                    collate_fn=collate, num_workers=0)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {device}")

model = mod.HHLModelV3(cfg_mt).to(device)
state = torch.load(HEARING / "phase4v3_results/checkpoints/phase4v3_delta_mt_best.pt",
                   map_location=device, weights_only=True)
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"ckpt: missing={len(missing)} unexpected={len(unexpected)}")
model.eval()

gi = pd.read_csv(HEARING / "data/features/gene_idx_lookup.csv")
gene_to_idx_inv = dict(zip(gi.gene_idx.astype(int), gi.gene.astype(str)))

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

# Compare with old saved preds for V3_dvd_full
old = pd.read_csv(HEARING / "phase4v3_results/preds/phase4v3_delta_mt_preds_V3_dvd_full.csv")
old_kc = old[old.gene == "KCNQ4"][["gene","protein_change","plm_pred_pb"]].rename(columns={"plm_pred_pb":"old_pb"})
print(f"old V3_dvd_full KCNQ4 preds: {len(old_kc)}")

new_kc = df_kc.iloc[idx].copy()
new_kc["new_pb"] = pa
m = new_kc.merge(old_kc, on=["gene","protein_change"])
print(f"merged: {len(m)}")
rho, _ = spearmanr(m.new_pb, m.old_pb)
print(f"Spearman(new, old) = {rho:.4f}  ← should be 1.0 if pipeline reproduces training")
print(f"max abs diff: {(m.new_pb-m.old_pb).abs().max():.4f}")
print(f"mean abs diff: {(m.new_pb-m.old_pb).abs().mean():.4f}")
print()
print("Sample:")
print(m[["protein_change","new_pb","old_pb"]].head(10))
