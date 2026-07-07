# HL-PLM — Hearing-Loss Protein Language Model

The multi-task protein language model that produces the language-model
signals consumed by **OtoVCE**. Given a missense variant `(gene,
protein_change)` in a hereditary-hearing-loss gene, HL-PLM outputs:

| Output column | Meaning | Produced by |
|---|---|---|
| `plm_pred_pb` | Pathogenicity probability (P vs B) | `sigmoid(Head A)` |
| `plm_mech_LOF` / `plm_mech_DN` / `plm_mech_trafficking` / `plm_mech_transport_LOF` | 4-class mechanism probabilities | `softmax(Head B)` |
| `plm_dbgain_pred` | Predicted audiometric dB-gain (OTOF gene-therapy response) | `Head E` (raw) |

This directory is a self-contained **inference** release of the model
described in the OtoVCE manuscript. It contains the model definition, the
trained adapter/head weights, the reference feature tables, the fitted
feature-scaler statistics, and a minimal scoring script. It is licensed
**MIT**, consistent with the rest of the repository.

The released checkpoint (`weights/phase4v3_delta_mt_best.pt`) is the
**`delta_mt`** configuration — the one OtoVCE actually reads (the enrichment
step ingests `phase4v3_delta_mt_preds_*.csv`). **All three heads
(pathogenicity, mechanism, dB-gain) are trained** in this checkpoint.

---

## Architecture

```
variant (gene, protein_change)
        │
        ├── WT window (±32 aa)  ──► ESM-2 t30 (150M, 640-d) + LoRA (r=8, q/k/v) ─► h_wt (640-d)
        ├── MUT window (±32 aa) ──►         (same encoder)                       ─► h_mut (640-d)
        │        (mutant residue substituted into the window → mutant IS encoded)
        │                                    per-residue = [h_mut - h_wt ; h_mut]  (1280-d)
        │
        ├── 9 hand / tabular features (standardised) ────────────────────┐
        │     gnomad_af, gnomad_af_missing, missense_z, loeuf_v4,        │
        │     cadd, revel, revel_missing, am_rankscore, plddt            │
        │                                                                 ▼
        └── learned 64-d gene embedding (164 HL genes) ─────►  concat → LayerNorm(1353)
                                                                          │
                                                              trunk MLP  1353→512→256 (GELU, dropout)
                                                                          │
                                         ┌────────────────────────────────┼─────────────────────────┐
                                         ▼                                ▼                          ▼
                                   Head A: Linear(256→1)          Head B: Linear(256→4)      Head E: Linear(256→1)
                                   pathogenicity                  mechanism (4-class)         dB-gain regression
```

Fused width = 1353 = 1280 (delta-embedding: 640 `h_mut − h_wt` + 640 `h_mut`)
+ 9 (hand) + 64 (gene). This checkpoint does **not** use AF2 spatial-neighbour
pooling.

Base backbone: **`facebook/esm2_t30_150M_UR50D`** (ESM-2, 150M params, 640-d;
Lin et al., *Science* 2023). The base weights are **downloaded from
HuggingFace at load time and are NOT redistributed here.** The checkpoint in
`weights/` contains only the trainable parameters (193 tensors: LoRA adapters
+ gene embedding + fusion LayerNorm + trunk + 3 heads, ~6.8 MB) and is loaded
on top of the frozen backbone with `strict=False` (the ~517 "missing" keys are
the frozen ESM-2 backbone supplied by HuggingFace; there are no unexpected
keys).

### `delta_mt` configuration (exact values)

The checkpoint corresponds to `ModelConfig`/`delta_mt_config()`:

| field | value |
|---|---|
| `name` | `delta_mt` |
| `use_delta_embedding` | `True`  (head input `[h_mut − h_wt ; h_mut]`) |
| `window_half` | `32`  (±32 aa window) |
| `use_af2_neighbors` | `False` |
| `use_head_b_mechanism` | `True`  (Head B **trained**) |
| `use_head_e_dbgain` | `True`  (Head E **trained**) |
| `plm_name` | `facebook/esm2_t30_150M_UR50D` |
| `plm_dim` | `640` |
| `lora_r` | `8`  (α = 16, dropout 0.1, targets = query/key/value) |
| `use_lora` | `True` |
| `use_gated_fusion` | `False` |
| `use_hierarchical` | `False` |

(Original training script: `V3Config(name='delta_mt', use_delta_embedding=True,
use_head_b_mechanism=True, use_head_e_dbgain=True)` with every other field at
its default. Training-time fields — `lr=1e-4`, `wd=0.05`, `epochs=8`,
`batch_train=4`, `head_b_weight=0.3`, `head_e_weight=0.3`, `SEED=42` — do not
affect inference.)

---

## Training data (summary)

- **Pathogenicity (Head A):** ClinVar hearing-loss missense variants with
  `LastEvaluated` **before 2024-01-01** (P/LP vs B/LB), across 164 HL genes;
  the post-2024 ClinVar set is held out as a temporal benchmark, and *OTOF* is
  additionally held out gene-wise for generalisation testing.
- **Mechanism (Head B, 4-class):** curated wet-lab functional assays collapsed
  to {LOF, DN, trafficking, transport_LOF} (see `data/mechanism_labels.csv`),
  supervised on the rows that carry a mechanism label.
- **dB-gain (Head E):** audiometric dB-gain measurements from *OTOF*
  gene-therapy patients (a small cohort — treat this head as exploratory).

---

## Files

```
plm/
├── model.py            model definition (ModelConfig + HLPLM) + variant→input helpers
├── predict.py          CLI inference entrypoint
├── requirements.txt    pinned-ish inference dependencies
├── README.md           this file
├── weights/
│   └── phase4v3_delta_mt_best.pt        trained adapters + heads (~6.8 MB)
└── data/
    ├── gene_sequences.csv     164 HL-gene reference protein sequences
    ├── gene_idx_lookup.csv    gene → embedding-index map (required; see note)
    ├── feature_scaler.json    StandardScaler mean/scale for the 9 hand features
    └── mechanism_labels.csv   4-class wet-lab mechanism labels (Head B reference)
```

---

## Install & run

```bash
pip install -r requirements.txt        # torch, transformers, peft, pandas, numpy, scikit-learn

# score one variant (3-letter HGVS protein change)
python predict.py --gene SLC26A4 --protein-change Val163Ile

# score a batch. CSV needs gene, protein_change; if the 9 FEATS columns are
# present they are treated as RAW and standardised with the bundled scaler.
python predict.py --csv variants.csv --out scored.csv
```

Example output (SLC26A4 Val163Ile, no hand features supplied):

```
   gene protein_change  plm_pred_pb  plm_mech_LOF  plm_mech_DN  plm_mech_trafficking  plm_mech_transport_LOF  plm_dbgain_pred
SLC26A4      Val163Ile       0.9800        0.8656       0.0308                0.0795                  0.0241           0.1266
```

(The mechanism head is LOF-dominant here, consistent with SLC26A4 being a
recessive loss-of-function gene.)

First run downloads `facebook/esm2_t30_150M_UR50D` (~600 MB) from HuggingFace;
subsequent runs use the local HF cache and work offline (`HF_HUB_OFFLINE=1`).

---

## Notes & caveats

1. **Hand features are external annotations.** To reproduce the paper's exact
   `plm_pred_pb`, supply the 9 raw `FEATS` values per variant (gnomAD AF, CADD,
   REVEL, AlphaMissense rankscore, LOEUF, missense-z, pLDDT, and the two
   `*_missing` flags). `predict.py` standardises them with the bundled
   `data/feature_scaler.json` (the `StandardScaler` mean/scale fitted on the
   training set), exactly as training did. If the FEATS columns are omitted they
   default to `0.0` (= the standardised training mean) and a warning is printed;
   the score then rests on the ESM-2 delta-embedding + gene branch only and will
   not equal the paper's value. (Delta-embedding means the mutant residue is
   encoded, so substitutions are still distinguished even without hand
   features — see the three-substitution example in the repo history.)

2. **`gene_idx_lookup.csv` is required.** The learned gene embedding is indexed
   by these exact integer IDs, so the checkpoint is unusable without this file.
   It is bundled here (public gene symbols + indices only).

3. **Base model not redistributed.** ESM-2 is fetched from HuggingFace; this
   release contains only the fine-tuned LoRA adapters and heads.

4. **dB-gain head is exploratory.** Head E was supervised on a small *OTOF*
   gene-therapy cohort; `plm_dbgain_pred` should be interpreted with that in
   mind.

> **Packaging note for maintainers:** the repo-root `.gitignore` `data/` rule
> would otherwise exclude `plm/data/` and `plm/weights/`; a local `plm/.gitignore`
> with `!/data/` and `!/weights/` negations re-includes them (verified with
> `git check-ignore`). Alternatively add `!plm/data/` / `!plm/weights/` to the
> root `.gitignore`.

---

## License

MIT — see the repository `LICENSE`. The base model
`facebook/esm2_t30_150M_UR50D` is distributed by Meta under the MIT license.

## Citation

If you use HL-PLM, please cite the OtoVCE manuscript (Ye S., Chen P., *under
review*) and the ESM-2 paper (Lin et al., *Science* 2023).
