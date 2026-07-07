"""Experiment 43 — Controlled mechanism-cue PERTURBATION (Reviewer 3, C1b).

Directly answers "what happens to the cue's benefit when the predicted
mechanism is wrong" with a controlled three-arm comparison on identical
retrieved literature:

  A  correct mechanism   (mech-aware; reused from 10_mechaware_ab.csv, ma_*)
  W  WRONG mechanism     (this script: mechanism flipped across the
                          loss-type <-> dominant-negative axis, injected at
                          0.95 confidence so the prompt gives confidently
                          wrong mechanism-specific guidance)
  G  generic / no cue    (reused from 10_mechaware_ab.csv, g_*)

Metrics per arm: PMIDs cited, quantitative-evidence rate, and the Fig-4-style
strength-as-classifier AUC (PS3 + PS4 - BS3) on labelled variants.

Interpretation target: if W sits at or above G (and the final call is robust,
Exp 42), the cue's benefit does not collapse when the mechanism is wrong.

Reuses cached retrieval (data/cache). ~200 LLM calls (DeepSeek-V3).
Outputs: results/43_mech_perturbation.csv / .md
"""
from __future__ import annotations
import re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "step5_experiments/results"

from src.agent.llm_client import LLMClient
from src.agent.brnich import evaluate_brnich
from src.agent.literature_retriever import retrieve_literature

N_PER_CLASS = 100      # up to this many pathogenic + this many benign
N_WORKERS = 16
SEED = 42
STRENGTH_PTS = {"very_strong": 8, "strong": 4, "moderate": 2, "supporting": 1,
                "none": 0, "stand_alone": 0, None: 0}

NUM_PATTERNS = [r"\bOR\s*[≥>=]\s*\d", r"\bn\s*=\s*\d", r"\b\d+\s*replicate",
    r"\b\d+\s*(unrelated\s*)?proband", r"\b\d+\s*(homo|compound)",
    r"p\s*[<≤]\s*0\.\d", r"\d+\s*%\s*(activity|reduction|loss)",
    r"voltage\s*clamp", r"current.*\d+\s*pA"]
def has_numeric(s):
    return bool(isinstance(s, str) and any(re.search(p, s, re.I) for p in NUM_PATTERNS))

def wrong_mech(top):
    """Flip across the loss-type <-> dominant-negative axis (adversarial)."""
    if top == "DN":
        return {"LOF": 0.95, "DN": 0.01, "trafficking": 0.02, "transport_LOF": 0.02}
    return {"LOF": 0.02, "DN": 0.95, "trafficking": 0.01, "transport_LOF": 0.02}

def strength_score(ps3, ps4, bs3):
    return (STRENGTH_PTS.get(str(ps3), 0) + STRENGTH_PTS.get(str(ps4), 0)
            - STRENGTH_PTS.get(str(bs3), 0))

# ── Load A/B set (has correct-mech ma_* and generic g_*), attach labels ─────
ab = pd.read_csv(RES / "10_mechaware_ab.csv", low_memory=False)
ylab = []
for split in ["val_temporal_extended", "val_holdgene_otof", "val_dvd_strong"]:
    a = pd.read_csv(ROOT / "step3_llm/outputs" / f"aggregated_{split}.csv",
                    low_memory=False)[["gene", "protein_change", "y"]]
    ylab.append(a)
ylab = pd.concat(ylab).dropna(subset=["y"]).drop_duplicates(["gene", "protein_change"])
ab = ab.merge(ylab, on=["gene", "protein_change"], how="inner")
ab = ab[ab["ma_top_mech"].notna() & (ab["ma_top_mech"] != "n/a")].copy()
ab["y"] = ab["y"].astype(int)

# stratified sample by label
rng = np.random.RandomState(SEED)
pos = ab[ab.y == 1]
neg = ab[ab.y == 0]
pos = pos.sample(min(N_PER_CLASS, len(pos)), random_state=SEED)
neg = neg.sample(min(N_PER_CLASS, len(neg)), random_state=SEED)
sample = pd.concat([pos, neg]).reset_index(drop=True)
print(f"Sampled {len(sample)} labelled variants ({len(pos)} path / {len(neg)} benign)")

out_csv = RES / "43_mech_perturbation.csv"
if out_csv.exists():
    existing = pd.read_csv(out_csv)
    done = set(zip(existing.gene, existing.protein_change))
    print(f"Resume: {len(done)} done")
else:
    existing = pd.DataFrame(); done = set()
todo = [r for _, r in sample.iterrows() if (r.gene, r.protein_change) not in done]
print(f"To run WRONG-mech arm: {len(todo)} variants")

llm = LLMClient()
new_rows, lock, t0 = [], threading.Lock(), time.time()

def _one(r):
    try:
        lit = retrieve_literature(gene=r.gene, protein_change=r.protein_change,
                                  disease_context="hearing loss", maxdate="2023/12/31")
        w = evaluate_brnich(gene=r.gene, variant=r.protein_change, literature=lit,
                            mech_probs=wrong_mech(r.ma_top_mech), llm_client=llm,
                            prompt_version="v2")
        return {"gene": r.gene, "protein_change": r.protein_change, "y": int(r.y),
                "true_top_mech": r.ma_top_mech,
                "wrong_mech_injected": "DN" if r.ma_top_mech != "DN" else "LOF",
                # correct-mech + generic reused from A/B
                "ma_PS3": r.ma_PS3, "ma_BS3": r.ma_BS3, "ma_PS4": r.ma_PS4,
                "ma_n_pmid": r.ma_n_pmid, "ma_has_numeric": bool(r.ma_has_numeric),
                "g_PS3": r.g_PS3, "g_BS3": r.g_BS3, "g_PS4": r.g_PS4,
                "g_n_pmid": r.g_n_pmid, "g_has_numeric": bool(r.g_has_numeric),
                # WRONG mech (new)
                "w_PS3": w.get("PS3_strength", "none"), "w_BS3": w.get("BS3_strength", "none"),
                "w_PS4": w.get("PS4_strength", "none"),
                "w_pmids": ",".join(w.get("pmid_cited", [])),
                "w_n_pmid": len(w.get("pmid_cited", [])),
                "w_has_numeric": has_numeric(w.get("rationale", "")),
                "n_lit": len(lit)}
    except Exception as e:
        return {"gene": r.gene, "protein_change": r.protein_change,
                "error": f"{type(e).__name__}: {str(e)[:150]}"}

with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
    futs = {pool.submit(_one, r): r for r in todo}
    done_n = 0
    for fut in as_completed(futs):
        rec = fut.result()
        with lock:
            new_rows.append(rec); done_n += 1
            if done_n % 20 == 0 or done_n == len(todo):
                print(f"  {done_n}/{len(todo)}  {(time.time()-t0)/60:.1f}min", flush=True)
                pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True).to_csv(out_csv, index=False)

final = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
final.to_csv(out_csv, index=False)
final = final[final.get("error").isna()] if "error" in final.columns else final
print(f"\nDone. {len(final)} rows.")

# ── Three-arm summary ───────────────────────────────────────────────────────
def arm_auc(df, pre):
    s = df.apply(lambda r: strength_score(r[f"{pre}_PS3"], r[f"{pre}_PS4"], r[f"{pre}_BS3"]), axis=1)
    y = df["y"].astype(int)
    try:
        return roc_auc_score(y, s) if y.nunique() > 1 else float("nan")
    except Exception:
        return float("nan")

md = ["# Controlled mechanism-cue perturbation (Exp 43)", "",
      f"N = {len(final)} labelled variants, identical retrieved literature per variant.",
      "Wrong mechanism = flipped across loss-type <-> dominant-negative axis, injected at 0.95.",
      "",
      "| Arm | Mean PMIDs cited | Quant-evidence rate | Strength-AUC (PS3+PS4-BS3) |",
      "|---|--:|--:|--:|",
      f"| A  correct mechanism | {final.ma_n_pmid.mean():.2f} | {final.ma_has_numeric.mean()*100:.1f}% | {arm_auc(final,'ma'):.3f} |",
      f"| W  WRONG mechanism   | {final.w_n_pmid.mean():.2f} | {final.w_has_numeric.mean()*100:.1f}% | {arm_auc(final,'w'):.3f} |",
      f"| G  generic (no cue)  | {final.g_n_pmid.mean():.2f} | {final.g_has_numeric.mean()*100:.1f}% | {arm_auc(final,'g'):.3f} |",
      "",
      "Read: if W >= G, the cue's benefit does not collapse when the mechanism "
      "is wrong; combined with the final-call robustness (Exp 42), a mis-predicted "
      "mechanism does not overturn the framework's evidence extraction or its call."]
(RES / "43_mech_perturbation.md").write_text("\n".join(md))
print("\n".join(md))
