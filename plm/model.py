"""
HL-PLM — Hearing-Loss Protein Language Model (inference-only extraction)
=======================================================================
Multi-task ESM-2 + LoRA model that produces the protein-language-model
signals consumed by OtoVCE:

  * Head A — pathogenicity (Pathogenic / Benign) logit  -> ``plm_pred_pb``
  * Head B — mechanism, 4-class {LOF, DN, trafficking, transport_LOF}
             -> ``plm_mech_*``
  * Head E — dB-gain regression (OTOF gene-therapy audiometric response)
             -> ``plm_dbgain_pred``

This file is a faithful extraction of the model definition in the private
training script ``pipeline/3_train/42_phase4_v3.py`` (config ``delta_mt`` — the
configuration OtoVCE actually reads: ``phase4v3_delta_mt_preds_*.csv``).
Training-only code (dataset, dataloaders, loss, optimiser, training loop) has
been removed; the model architecture and the variant->input logic are preserved
**verbatim** so the released checkpoint loads and reproduces the paper's
per-variant predictions.

``delta_mt`` = ``use_delta_embedding=True, use_head_b_mechanism=True,
use_head_e_dbgain=True`` (every other field default; ``use_af2_neighbors=False``).
All three heads are trained. Because of delta-embedding the model forwards BOTH
the wild-type and the mutant sequence window and feeds the head input
``[h_mut - h_wt ; h_mut]``, so the mutant residue IS encoded.

Base model (NOT redistributed here — downloaded from HuggingFace at load time):
  facebook/esm2_t30_150M_UR50D   (Lin et al., 2023; ESM-2, 150M params, 640-dim)

The released checkpoint (``weights/phase4v3_delta_mt_best.pt``) contains ONLY the
trainable parameters: LoRA adapters (q/k/v, r=8) + gene embedding + fusion
LayerNorm + trunk MLP + the three linear heads. Load it with ``strict=False`` on
top of the frozen HuggingFace ESM-2 backbone.

Licence: MIT (same as the OtoVCE repository).
"""
import json as _json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel
from peft import LoraConfig, get_peft_model

# ---------------------------------------------------------------------------
# Constants (identical to the training script)
# ---------------------------------------------------------------------------
# Hand-crafted / tabular features fused alongside the PLM embedding. Order matters:
# it must match the column order the training StandardScaler was fitted on
# (see data/feature_scaler.json).
FEATS = ['gnomad_af', 'gnomad_af_missing', 'missense_z', 'loeuf_v4',
         'cadd', 'revel', 'revel_missing', 'am_rankscore', 'plddt']

# Mechanism taxonomy: raw wet-lab class -> collapsed class used by Head B.
MECH_4CLASS = {
    'transport_LOF': 'transport_LOF',
    'trafficking':    'trafficking',
    'DN_gating':      'DN',
    'LOF':            'LOF',
    'motor_LOF':      'LOF',
    'tail_LOF':       'LOF',
    'IQ_LOF':         'LOF',
    'FERM2_cargo_LOF': 'LOF',
    'MyTH4_LOF':      'LOF',
    'DN':             'DN',
    'functional':     'functional',
}
# Final 4 classes kept for Head B (order fixes the softmax column order).
MECH_KEEP = ['LOF', 'DN', 'trafficking', 'transport_LOF']
mech_label_map = {m: i for i, m in enumerate(MECH_KEEP)}

# Architecture dimensions (fixed by the released checkpoint).
N_GENES = 164          # gene-embedding vocabulary (see data/gene_idx_lookup.csv)
GENE_TOK_DIM = 64
N_HAND = len(FEATS)    # 9
N_MECH = len(MECH_KEEP)  # 4

_HERE = Path(__file__).resolve().parent
_DEFAULT_AF2 = _HERE / 'data' / 'af2_neighbors.json'


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Model hyper-parameters. Defaults reproduce the paper's ``delta_mt``
    checkpoint. See ``delta_mt_config()`` for the exact instance used."""
    name: str = 'delta_mt'

    # Architecture — PLM performance
    use_delta_embedding: bool = True      # ESM-Effect Δ head ([h_mut-h_wt; h_mut])
    window_half: int = 32                 # sequence window is ±window_half aa
    use_af2_neighbors: bool = False       # AF2 spatial-neighbour pooling (OFF for delta_mt)
    af2_neighbor_k: int = 8

    # Multi-task heads — supervision toggles (affect TRAINING only; the heads
    # themselves are always instantiated so the checkpoint always loads). All ON
    # for delta_mt, so all three heads are trained.
    use_head_b_mechanism: bool = True     # 4-class mechanism supervised
    use_head_e_dbgain: bool = True        # dB-gain supervised

    # Backbone
    plm_name: str = 'facebook/esm2_t30_150M_UR50D'
    plm_dim: int = 640                    # 640 for the 150M model
    lora_r: int = 8
    use_lora: bool = True

    # Variant fusion / hierarchy variants (OFF for this checkpoint)
    use_gated_fusion: bool = False
    use_hierarchical: bool = False

    # Path to the AF2 neighbour lookup json (only used if use_af2_neighbors)
    af2_neighbors_path: Optional[str] = None


def delta_mt_config() -> ModelConfig:
    """Return the exact config that produced ``phase4v3_delta_mt_best.pt``.

    Equivalent to ``V3Config(name='delta_mt', use_delta_embedding=True,
    use_head_b_mechanism=True, use_head_e_dbgain=True)`` in the training script
    (every other field left at its dataclass default; use_af2_neighbors=False)."""
    return ModelConfig(
        name='delta_mt',
        use_delta_embedding=True,
        window_half=32,
        use_af2_neighbors=False,
        use_head_b_mechanism=True,
        use_head_e_dbgain=True,
        plm_name='facebook/esm2_t30_150M_UR50D',
        plm_dim=640,
        lora_r=8,
        use_lora=True,
        use_gated_fusion=False,
        use_hierarchical=False,
    )


# Backwards-compatible alias (the training script named the dataclass V3Config).
V3Config = ModelConfig


# ---------------------------------------------------------------------------
# Variant -> model-input helpers (verbatim from the training script)
# ---------------------------------------------------------------------------
def load_af2_neighbors(path: Optional[Path] = None) -> dict:
    """Load AF2 spatial-neighbour lookup: json keyed 'GENE|pos' -> [positions].
    Only used when ``use_af2_neighbors`` is True (it is False for the released
    delta_mt checkpoint, so this is unused here). Kept for architectural fidelity
    with the training script."""
    p = Path(path) if path is not None else _DEFAULT_AF2
    if p.exists():
        with open(p) as f:
            d = _json.load(f)
        out = {}
        for k, v in d.items():
            g, pos = k.split('|')
            out[(g, int(pos))] = v
        return out
    return {}


def extract_window(seq, aa_pos, half):
    """Return (window_substring, rel_pos_within_window) for a ±half aa window
    centred on 1-based residue ``aa_pos``. Returns (None, None) if out of range."""
    if seq is None or pd.isna(aa_pos) or (isinstance(seq, float) and pd.isna(seq)):
        return None, None
    p = int(aa_pos) - 1
    L = len(seq)
    if p < 0 or p >= L:
        return None, None
    start = max(0, p - half)
    end = min(L, p + half + 1)
    return seq[start:end], p - start


_AA3TO1 = {
    'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C', 'Glu': 'E',
    'Gln': 'Q', 'Gly': 'G', 'His': 'H', 'Ile': 'I', 'Leu': 'L', 'Lys': 'K',
    'Met': 'M', 'Phe': 'F', 'Pro': 'P', 'Ser': 'S', 'Thr': 'T', 'Trp': 'W',
    'Tyr': 'Y', 'Val': 'V', 'Ter': '*', 'Sec': 'U', 'Pyl': 'O',
}


def parse_mut_aa(protein_change):
    """'Arg34Cys' -> ('R','C',34); 'Trp1241Ter' -> ('W','*',1241).
    Returns (None, None, None) if unparseable."""
    m = re.match(r'^([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|Ter|\*)$', str(protein_change))
    if not m:
        return None, None, None
    wt3, pos, mut3 = m.group(1), int(m.group(2)), m.group(3)
    wt1 = _AA3TO1.get(wt3)
    mut1 = _AA3TO1.get(mut3, mut3 if mut3 == '*' else None)
    return wt1, mut1, pos


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class HLPLM(nn.Module):
    """Hearing-loss multi-task PLM. Submodule attribute names are kept identical
    to the training script so the released state_dict loads unchanged."""

    def __init__(self, cfg: ModelConfig, verbose: bool = True):
        super().__init__()
        self.cfg = cfg
        self.esm = AutoModel.from_pretrained(cfg.plm_name)
        for p in self.esm.parameters():
            p.requires_grad_(False)
        if cfg.use_lora:
            self.esm = get_peft_model(self.esm, LoraConfig(
                r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, lora_dropout=0.1, bias='none',
                target_modules=['query', 'key', 'value'],
            ))

        self.gene_emb = nn.Embedding(N_GENES, GENE_TOK_DIM)
        nn.init.normal_(self.gene_emb.weight, std=0.02)

        self.af2_neighbors = load_af2_neighbors(cfg.af2_neighbors_path) if cfg.use_af2_neighbors else {}

        # Per-residue embedding dim:
        #   base plm_dim (h_mut)  [+ plm_dim if delta]  [+ plm_dim if af2 neighbours]
        # delta_mt -> 640 (h_mut) + 640 (h_mut - h_wt) = 1280.
        per_residue_dim = cfg.plm_dim
        if cfg.use_delta_embedding:
            per_residue_dim += cfg.plm_dim
        if cfg.use_af2_neighbors:
            per_residue_dim += cfg.plm_dim
        self._per_res_dim = per_residue_dim

        head_a_input_dim = 256 + (N_MECH if cfg.use_hierarchical else 0)

        if cfg.use_gated_fusion:
            self.gate_per_res = nn.Sequential(nn.Linear(per_residue_dim, per_residue_dim), nn.Sigmoid())
            self.gate_hand = nn.Sequential(nn.Linear(N_HAND, N_HAND), nn.Sigmoid())
            self.gate_gene = nn.Sequential(nn.Linear(GENE_TOK_DIM, GENE_TOK_DIM), nn.Sigmoid())

        fused_dim = per_residue_dim + N_HAND + GENE_TOK_DIM  # 1280 + 9 + 64 = 1353
        self.fuse_norm = nn.LayerNorm(fused_dim)

        trunk_hidden = 512
        self.trunk = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(fused_dim, trunk_hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(trunk_hidden, 256),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.head_a = nn.Linear(head_a_input_dim, 1)   # pathogenicity
        self.head_b = nn.Linear(256, N_MECH)           # mechanism (4-class)
        self.head_e = nn.Linear(256, 1)                # dB-gain regression

    # -- encoders --------------------------------------------------------
    def encode_pooled(self, ids, mask, rel_pos):
        """Per-residue embedding at the variant position, [B, plm_dim].
        ESM-2 prepends <cls>, so residue index `rel_pos` -> token `rel_pos + 1`."""
        out = self.esm(input_ids=ids, attention_mask=mask)
        h = out.last_hidden_state
        b_idx = torch.arange(h.size(0), device=h.device)
        return h[b_idx, rel_pos + 1]

    def encode_with_neighbors(self, ids, mask, rel_pos, gidx, gene_to_idx_inv, aa_pos_list):
        """AF2 neighbour-pool variant (unused for delta_mt; kept for fidelity)."""
        out = self.esm(input_ids=ids, attention_mask=mask)
        h = out.last_hidden_state
        b_idx = torch.arange(h.size(0), device=h.device)
        residue_emb = h[b_idx, rel_pos + 1]
        neighbor_emb_means = []
        for i in range(h.size(0)):
            gene_name = gene_to_idx_inv.get(int(gidx[i].item()))
            aa_pos = int(aa_pos_list[i])
            window_start = aa_pos - self.cfg.window_half
            nbrs = self.af2_neighbors.get(f'{gene_name}|{aa_pos}', [])[:self.cfg.af2_neighbor_k]
            valid_rel = []
            for n in nbrs:
                rel_n = (n - window_start) + 1
                if 0 < rel_n < h.size(1) and mask[i, rel_n] == 1:
                    valid_rel.append(rel_n)
            if valid_rel:
                neighbor_emb_means.append(h[i, valid_rel].mean(dim=0))
            else:
                neighbor_emb_means.append(torch.zeros(h.size(-1), device=h.device))
        neighbor_emb = torch.stack(neighbor_emb_means)
        return residue_emb, neighbor_emb

    # -- forward ---------------------------------------------------------
    def forward(self, wt_ids, wt_mask, mut_ids, mut_mask, rel_pos, hand, gidx,
                training_dropout=False, gene_to_idx_inv=None, aa_pos_list=None):
        if self.cfg.use_af2_neighbors:
            assert gene_to_idx_inv is not None and aa_pos_list is not None
            h_mut, h_nbr = self.encode_with_neighbors(mut_ids, mut_mask, rel_pos, gidx,
                                                      gene_to_idx_inv, aa_pos_list)
            if self.cfg.use_delta_embedding:
                h_wt = self.encode_pooled(wt_ids, wt_mask, rel_pos)
                per_res = torch.cat([h_mut - h_wt, h_mut, h_nbr], dim=-1)
            else:
                per_res = torch.cat([h_mut, h_nbr], dim=-1)
        else:
            # delta_mt path: encode BOTH windows; head input = [h_mut - h_wt ; h_mut].
            h_mut = self.encode_pooled(mut_ids, mut_mask, rel_pos)
            if self.cfg.use_delta_embedding:
                h_wt = self.encode_pooled(wt_ids, wt_mask, rel_pos)
                per_res = torch.cat([h_mut - h_wt, h_mut], dim=-1)
            else:
                per_res = h_mut

        gtok = self.gene_emb(gidx)

        if self.cfg.use_gated_fusion:
            per_res = per_res * self.gate_per_res(per_res)
            hand = hand * self.gate_hand(hand)
            gtok = gtok * self.gate_gene(gtok)

        fused = torch.cat([per_res, hand, gtok], dim=-1)
        fused = self.fuse_norm(fused)
        trunk_out = self.trunk(fused)

        out_b = self.head_b(trunk_out)                 # [B, N_MECH]
        if self.cfg.use_hierarchical:
            mech_logits = out_b.detach() if self.training else out_b
            head_a_input = torch.cat([trunk_out, mech_logits], dim=-1)
        else:
            head_a_input = trunk_out
        out_a = self.head_a(head_a_input).squeeze(-1)  # pathogenicity logit
        out_e = self.head_e(trunk_out).squeeze(-1)     # dB-gain (raw)
        return out_a, out_b, out_e, fused


# Backwards-compatible alias (training script name).
HHLModelV3 = HLPLM


def load_model(checkpoint_path, cfg: Optional[ModelConfig] = None,
               device: str = 'cpu', verbose: bool = True):
    """Instantiate HLPLM and load the released checkpoint (trainable params only).

    Missing keys correspond to the frozen ESM-2 backbone (loaded from HuggingFace);
    there should be no unexpected keys. Returns (model, missing, unexpected)."""
    if cfg is None:
        cfg = delta_mt_config()
    model = HLPLM(cfg, verbose=verbose).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.eval()
    if verbose:
        n_backbone_missing = sum(1 for k in missing if k.startswith('esm.'))
        print(f'[load] checkpoint={checkpoint_path}', flush=True)
        print(f'[load] loaded {len(state)} tensors; missing={len(missing)} '
              f'({n_backbone_missing} frozen-backbone), unexpected={len(unexpected)}', flush=True)
    return model, missing, unexpected
