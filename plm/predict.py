#!/usr/bin/env python3
"""
HL-PLM inference entrypoint  (delta_mt checkpoint)
==================================================
Score hearing-loss missense variants with the released ``delta_mt`` checkpoint
and emit the exact columns that OtoVCE consumes:

  plm_pred_pb              pathogenicity probability   = sigmoid(Head A)
  plm_mech_LOF             mechanism P(LOF)            \
  plm_mech_DN              mechanism P(DN)              |  softmax(Head B)
  plm_mech_trafficking     mechanism P(trafficking)    |
  plm_mech_transport_LOF   mechanism P(transport_LOF) /
  plm_dbgain_pred          predicted dB-gain (raw)     = Head E output

These are produced identically to the ``save_per_variant_preds`` block of the
training script (``pa = sigmoid(out_a)``, ``pb = softmax(out_b)``, ``pe = out_e``),
so column semantics match the paper's saved ``phase4v3_delta_mt_preds_*.csv``.

All three heads are TRAINED in this checkpoint. Because ``use_delta_embedding``
is True, the model encodes BOTH the wild-type and the mutant sequence window
(head input ``[h_mut - h_wt ; h_mut]``); the mutant residue is therefore encoded
and different substitutions at a residue receive different scores even before the
hand features are considered.

Usage
-----
  # single variant (3-letter HGVS protein change)
  python predict.py --gene SLC26A4 --protein-change Val163Ile

  # batch from a CSV (needs at least: gene, protein_change).
  # If the 9 hand-feature columns are present they are standardised with the
  # bundled training scaler and used; otherwise they default to the training mean.
  python predict.py --csv variants.csv --out scored.csv

Hand features & exact reproduction
----------------------------------
The model fuses a 9-dim hand-feature vector (model.FEATS) standardised with a
StandardScaler fitted on the training set. The scaler's mean/scale are bundled
(data/feature_scaler.json), so if you supply the 9 RAW feature values this script
standardises them exactly as training did. The per-variant RAW features
themselves (gnomAD AF, CADD, REVEL, AlphaMissense rankscore, LOEUF, missense-z,
pLDDT, and the two *_missing flags) are external annotations you must provide to
reproduce the paper's numbers. If the FEATS columns are absent, they default to
0.0 (= the standardised training mean) and a warning is printed; the prediction
then rests on the ESM-2 delta-embedding + gene branch only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from model import (delta_mt_config, load_model, extract_window, parse_mut_aa,
                   FEATS, MECH_KEEP)

HERE = Path(__file__).resolve().parent
DEFAULT_CKPT = HERE / 'weights' / 'phase4v3_delta_mt_best.pt'
DEFAULT_DATA = HERE / 'data'


def load_lookups(data_dir: Path):
    """Load gene sequences, the gene->index map, and the feature scaler."""
    seqs = pd.read_csv(data_dir / 'gene_sequences.csv').set_index('gene')
    gidx_df = pd.read_csv(data_dir / 'gene_idx_lookup.csv')
    gene_to_idx = dict(zip(gidx_df['gene'].astype(str), gidx_df['gene_idx'].astype(int)))
    gene_to_idx_inv = dict(zip(gidx_df['gene_idx'].astype(int), gidx_df['gene'].astype(str)))
    scaler = None
    sp = data_dir / 'feature_scaler.json'
    if sp.exists():
        d = json.load(open(sp))
        # align to FEATS order defensively
        order = {f: i for i, f in enumerate(d['feats'])}
        mean = np.array([d['mean'][order[f]] for f in FEATS], dtype=np.float32)
        scale = np.array([d['scale'][order[f]] for f in FEATS], dtype=np.float32)
        scaler = (mean, scale)
    return seqs, gene_to_idx, gene_to_idx_inv, scaler


def build_inputs(df, seqs, gene_to_idx, scaler, cfg, features_mode='raw'):
    """Turn a dataframe with columns (gene, protein_change[, FEATS...]) into the
    per-variant records the model expects. Mirrors MultiTaskDataset exactly.

    features_mode: 'raw' -> standardise provided FEATS with the bundled scaler;
                   'standardized' -> use provided FEATS as-is.
    Returns (records, dropped, have_feats)."""
    records, dropped = [], []
    have_feats = all(f in df.columns for f in FEATS)
    for _, r in df.iterrows():
        gene = str(r['gene'])
        pc = str(r['protein_change'])
        if gene not in seqs.index:
            dropped.append((gene, pc, 'gene not in gene_sequences.csv')); continue
        if gene not in gene_to_idx:
            dropped.append((gene, pc, 'gene not in gene_idx_lookup.csv')); continue
        wt1, mut1, pos = parse_mut_aa(pc)
        if pos is None:
            dropped.append((gene, pc, 'unparseable protein_change')); continue
        seq = seqs.loc[gene, 'sequence']
        w_wt, rel = extract_window(seq, pos, cfg.window_half)
        if w_wt is None:
            dropped.append((gene, pc, 'aa_pos out of sequence range')); continue
        # Mirror MultiTaskDataset: with delta-embedding ON, build the mutant window
        # by substituting the mutant residue into the WT window.
        if cfg.use_delta_embedding and mut1 is not None and mut1 != '*':
            w_mut = list(w_wt); w_mut[rel] = mut1; w_mut = ''.join(w_mut)
        else:
            w_mut = w_wt
        if have_feats:
            hand = r[FEATS].to_numpy(dtype=np.float32)
            if features_mode == 'raw' and scaler is not None:
                mean, scale = scaler
                hand = (hand - mean) / scale
        else:
            hand = np.zeros(len(FEATS), dtype=np.float32)
        records.append({
            'gene': gene, 'protein_change': pc,
            'window_wt': w_wt, 'window_mut': w_mut,
            'rel_pos': int(rel), 'aa_pos': int(pos),
            'gidx': int(gene_to_idx[gene]),
            'hand': hand,
        })
    return records, dropped, have_feats


@torch.no_grad()
def predict(records, model, tokenizer, gene_to_idx_inv, device='cpu', batch_size=16):
    """Run the model over prepared records and return per-variant output arrays."""
    pa_all, pb_all, pe_all = [], [], []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        enc_wt = tokenizer([b['window_wt'] for b in batch], padding=True, return_tensors='pt')
        enc_mut = tokenizer([b['window_mut'] for b in batch], padding=True, return_tensors='pt')
        rel_pos = torch.tensor([b['rel_pos'] for b in batch], dtype=torch.long, device=device)
        aa_pos = torch.tensor([b['aa_pos'] for b in batch], dtype=torch.long, device=device)
        gidx = torch.tensor([b['gidx'] for b in batch], dtype=torch.long, device=device)
        hand = torch.tensor(np.stack([b['hand'] for b in batch]), dtype=torch.float32, device=device)
        out_a, out_b, out_e, _ = model(
            enc_wt['input_ids'].to(device), enc_wt['attention_mask'].to(device),
            enc_mut['input_ids'].to(device), enc_mut['attention_mask'].to(device),
            rel_pos, hand, gidx,
            training_dropout=False,
            gene_to_idx_inv=gene_to_idx_inv,
            aa_pos_list=aa_pos.tolist(),
        )
        pa_all.append(torch.sigmoid(out_a.float()).cpu().numpy().reshape(-1))
        pb_all.append(torch.softmax(out_b.float(), dim=-1).cpu().numpy())
        pe_all.append(out_e.float().cpu().numpy().reshape(-1))
    return (np.concatenate(pa_all), np.concatenate(pb_all, axis=0), np.concatenate(pe_all))


def main():
    ap = argparse.ArgumentParser(description='HL-PLM variant scoring (OtoVCE PLM signals).')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--gene', type=str, help='Gene symbol, e.g. SLC26A4')
    g.add_argument('--csv', type=str, help='Input CSV with columns gene, protein_change [, FEATS...]')
    ap.add_argument('--protein-change', type=str, help="3-letter HGVS, e.g. 'Val163Ile' (with --gene)")
    ap.add_argument('--out', type=str, default=None, help='Output CSV path (defaults to stdout)')
    ap.add_argument('--checkpoint', type=str, default=str(DEFAULT_CKPT))
    ap.add_argument('--data-dir', type=str, default=str(DEFAULT_DATA))
    ap.add_argument('--features', choices=['raw', 'standardized'], default='raw',
                    help="How to interpret supplied FEATS columns: 'raw' (default; "
                         "standardise with bundled scaler) or 'standardized' (use as-is)")
    ap.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda', 'mps'])
    ap.add_argument('--batch-size', type=int, default=16)
    args = ap.parse_args()

    if args.gene and not args.protein_change:
        ap.error('--protein-change is required with --gene')

    cfg = delta_mt_config()

    if args.csv:
        df = pd.read_csv(args.csv)
        if 'gene' not in df.columns or 'protein_change' not in df.columns:
            ap.error("--csv must contain 'gene' and 'protein_change' columns")
    else:
        df = pd.DataFrame([{'gene': args.gene, 'protein_change': args.protein_change}])

    seqs, gene_to_idx, gene_to_idx_inv, scaler = load_lookups(Path(args.data_dir))
    records, dropped, have_feats = build_inputs(df, seqs, gene_to_idx, scaler, cfg,
                                                features_mode=args.features)

    if not have_feats:
        print('[warn] hand-feature columns (%s) not found -> using 0.0 (= standardised '
              'training mean). Scores will NOT match the paper exactly. '
              'Supply the 9 raw features to reproduce paper numbers.'
              % ', '.join(FEATS), file=sys.stderr)
    elif args.features == 'raw' and scaler is None:
        print('[warn] --features raw but data/feature_scaler.json missing; using values as-is.',
              file=sys.stderr)
    if dropped:
        print(f'[warn] dropped {len(dropped)} variant(s):', file=sys.stderr)
        for gn, pc, why in dropped[:20]:
            print(f'        {gn} {pc}: {why}', file=sys.stderr)
    if not records:
        print('[error] no scorable variants.', file=sys.stderr)
        sys.exit(1)

    print(f'[model] loading delta_mt checkpoint on {args.device} ...', file=sys.stderr)
    model, missing, unexpected = load_model(args.checkpoint, cfg, device=args.device, verbose=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.plm_name)

    pa, pb, pe = predict(records, model, tokenizer, gene_to_idx_inv,
                         device=args.device, batch_size=args.batch_size)

    out = pd.DataFrame({
        'gene': [r['gene'] for r in records],
        'protein_change': [r['protein_change'] for r in records],
        'plm_pred_pb': pa,
    })
    for k, m in enumerate(MECH_KEEP):
        out[f'plm_mech_{m}'] = pb[:, k]
    out['plm_dbgain_pred'] = pe

    if args.out:
        out.to_csv(args.out, index=False)
        print(f'[done] wrote {len(out)} rows -> {args.out}', file=sys.stderr)
    else:
        print(out.to_string(index=False))


if __name__ == '__main__':
    main()
