"""
src/scoring/run_agent_full.py — Step 3 实际入口 (被 scripts/03_run.sh 调用)

INPUT:
  data/cache/enriched_<split>_with_hhl_and_clean_predictors.parquet
  (备选 fallback: enriched_<split>_with_hhl.parquet 等,按优先级顺序找)

OUTPUT:
  data/cache/agent_run_<split>_<N>.parquet
  (之后会被 04_aggregate.py 重聚合成 _v3_pp3_active.parquet)

跑法:
  bash scripts/03_run.sh                                                # 推荐
  python -m src.scoring.run_agent_full val_temporal_extended 1885       # 单跑
  N_WORKERS=8 python -m src.scoring.run_agent_full val_temporal_extended 500

依赖:
  DEEPSEEK_API_KEY      (.env)
  NCBI_API_KEY          (.env, 可选)
  src/rules/*           (规则引擎)
  src/agent/*           (LLM 评估)

干啥:
  对每个变体跑规则引擎两次:
    (1) baseline (不调 LLM) — 用作对照
    (2) with agent (Tier 1 deterministic + Tier 2 LLM) — 仅 VUS 才触发
  每 CHECKPOINT_EVERY=50 个存档一次,中断后续跑 = resume。

并发:
  N_WORKERS 个 VUS 变体并发跑 (ThreadPoolExecutor)。
  NCBI 全局限速 (src/agent/pubmed.py)。
  V1/V2 LLM 调用在同一个 worker 内并发。
  非 VUS 变体跳过 LLM,不花钱。
"""

from __future__ import annotations
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rules.hl_vcep_engine import run_rules_on_row, tavtigian_score
from src.rules.context import variant_from_row
from src.rules.hhl_prior_rules import is_dl_rule_disagreement
from src.agent.llm_client import LLMClient
from src.agent.literature_retriever import retrieve_literature, format_for_llm
from src.agent.verifier import verify_classification
from src.agent.adjudicator import adjudicate


CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")
CHECKPOINT_EVERY = 50
N_WORKERS = int(os.environ.get("N_WORKERS", "4"))  # variant-level concurrency

# Cost-control switches (default off to keep current behaviour stable):
#   ENABLE_VERIFIER=1      → verifier pass on rule-engine confident P/B
#                            calls (skipped LP/LB to halve cost).
#   ENABLE_ADJUDICATOR=1   → adjudicator on variants whose classification
#                            changed during the pipeline (changed_state).
#   BRNICH_ENSEMBLE=1      → revert to V1+V2 ensemble (default V2-only).
#   DRY_RUN=1              → estimate LLM call count + cost; no calls.
ENABLE_VERIFIER = os.environ.get("ENABLE_VERIFIER", "").lower() in ("1", "true", "yes")
ENABLE_ADJUDICATOR = os.environ.get("ENABLE_ADJUDICATOR", "").lower() in ("1", "true", "yes")
DRY_RUN = os.environ.get("DRY_RUN", "").lower() in ("1", "true", "yes")
BRNICH_ENSEMBLE = os.environ.get("BRNICH_ENSEMBLE", "").lower() in ("1", "true", "yes")

# DeepSeek-V3 chat pricing (2026-04, off-peak factored in observed runs):
#   input  $0.27 / 1 M tokens   output $1.10 / 1 M tokens
#   typical Brnich call: ~26 k input + 700 output = ~$0.0078
#   verifier / adjudicator are smaller (one prompt, ~10 k in + 400 out).
COST_PER_BRNICH_CALL = 0.008
COST_PER_AUX_CALL = 0.004


def _run_audit_passes(existing: pd.DataFrame, sample: pd.DataFrame,
                      out_path: Path, llm: LLMClient,
                      maxdate: str | None) -> None:
    """Run verifier + adjudicator on an already-processed parquet.

    Used both inline (after Tier 2) and in audit-only mode (when the
    Tier 2 cache is already complete and we just want to layer on the
    audit passes).
    """
    AUDIT_CHECKPOINT_EVERY = 50  # Save partial v_records every 50 variants.
    AUDIT_WORKERS = N_WORKERS    # Parallel verifier / adjudicator workers.

    if ENABLE_VERIFIER:
        verifier_targets = existing[
            existing["class_with_agent"].isin(["Pathogenic", "Benign"])
            & (existing["tier"] != "error")
        ].copy()
        n_targets = len(verifier_targets)
        print(f"\n=== Verifier pass on {n_targets} P/B variants  "
              f"(workers={AUDIT_WORKERS}, checkpoint every {AUDIT_CHECKPOINT_EVERY}) ===",
              flush=True)
        v_records: list[dict] = []
        v_demoted = 0
        # Resume support for verifier: if a sidecar exists, skip processed.
        v_sidecar = out_path.with_name(out_path.stem + "_verifier.parquet")
        already_done = set()
        if v_sidecar.exists():
            prev = pd.read_parquet(v_sidecar)
            already_done = set(zip(prev.gene, prev.protein_change))
            v_records.extend(prev.to_dict("records"))
            v_demoted = (prev.verifier_demotion == "to_vus").sum() if "verifier_demotion" in prev.columns else 0
            print(f"  Resuming: {len(already_done)} variants already verified",
                  flush=True)

        remaining_v = verifier_targets[
            ~verifier_targets.apply(
                lambda r: (r["gene"], r["protein_change"]) in already_done, axis=1)
        ].reset_index()
        print(f"  Remaining: {len(remaining_v)} variants", flush=True)

        v_lock = threading.Lock()
        def _verify_one(payload):
            i, row = payload
            try:
                recs = retrieve_literature(
                    row["gene"], row["protein_change"], max_pmids=4,
                    maxdate=maxdate, verbose=False,
                )
                lit = format_for_llm(recs)
                m = sample[(sample.gene == row["gene"])
                           & (sample.protein_change == row["protein_change"])]
                if len(m) == 0:
                    return None
                v = variant_from_row(m.iloc[0])
                ver = verify_classification(v, row["class_with_agent"], lit,
                                            llm_client=llm)
                return (i, {
                    "gene": row["gene"], "protein_change": row["protein_change"],
                    "verifier_verdict": ver.get("verdict"),
                    "verifier_demotion": ver.get("demotion"),
                    "verifier_rationale": (ver.get("rationale") or "")[:300],
                    "verifier_pmids_cited": ",".join(ver.get("pmids_cited") or []),
                })
            except Exception as e:
                return (i, {
                    "gene": row["gene"], "protein_change": row["protein_change"],
                    "verifier_verdict": "error",
                    "verifier_demotion": "none",
                    "verifier_rationale": str(e)[:120],
                    "verifier_pmids_cited": "",
                })

        v_t_start = time.time()
        v_completed = 0
        with ThreadPoolExecutor(max_workers=AUDIT_WORKERS) as pool:
            futures = {
                pool.submit(_verify_one, (orig_i, row)): orig_i
                for orig_i, row in zip(remaining_v["index"].tolist(),
                                       remaining_v.to_dict("records"))
            }
            for fut in as_completed(futures):
                result = fut.result()
                if result is None:
                    continue
                orig_i, rec = result
                with v_lock:
                    v_records.append(rec)
                    v_completed += 1
                    if rec.get("verifier_demotion") == "to_vus":
                        v_demoted += 1
                        existing.loc[orig_i, "class_with_agent"] = "VUS"
                        existing.loc[orig_i, "verifier_demoted"] = True
                    elapsed = time.time() - v_t_start
                    rate = v_completed / max(elapsed, 1)
                    eta = (len(remaining_v) - v_completed) / max(rate, 0.001) / 60
                    if v_completed % 10 == 0 or v_completed == len(remaining_v):
                        print(f"  [verifier {v_completed}/{len(remaining_v)}] "
                              f"{rec['gene']} {rec['protein_change']}: "
                              f"{rec.get('verifier_verdict','?')}  "
                              f"(ETA {eta:.1f} min, demoted={v_demoted})",
                              flush=True)
                    if len(v_records) % AUDIT_CHECKPOINT_EVERY == 0:
                        ver_df = pd.DataFrame(v_records)
                        ver_df.to_parquet(v_sidecar, index=False)
                        existing.to_parquet(out_path, index=False)
                        print(f"  [CHECKPOINT] saved {len(v_records)} verifier "
                              f"records + main parquet", flush=True)
        # Final save
        if v_records:
            pd.DataFrame(v_records).to_parquet(v_sidecar, index=False)
        existing.to_parquet(out_path, index=False)
        print(f"  Verifier complete: demoted {v_demoted} P/B to VUS "
              f"({(v_demoted/n_targets if n_targets else 0):.1%})", flush=True)

    if ENABLE_ADJUDICATOR:
        adjud_targets = existing[
            existing["class_with_agent"] != existing["class_baseline"]
        ].copy()
        n_a_targets = len(adjud_targets)
        print(f"\n=== Adjudicator pass on {n_a_targets} changed-state "
              f"variants  (workers={AUDIT_WORKERS}) ===", flush=True)
        a_records: list[dict] = []
        a_sidecar = out_path.with_name(out_path.stem + "_adjudicator.parquet")
        a_done = set()
        if a_sidecar.exists():
            prev_a = pd.read_parquet(a_sidecar)
            a_done = set(zip(prev_a.gene, prev_a.protein_change))
            a_records.extend(prev_a.to_dict("records"))
            print(f"  Resuming: {len(a_done)} variants already adjudicated",
                  flush=True)
        remaining_a = adjud_targets[
            ~adjud_targets.apply(
                lambda r: (r["gene"], r["protein_change"]) in a_done, axis=1)
        ].reset_index()

        a_lock = threading.Lock()
        def _adjud_one(payload):
            i, row = payload
            try:
                m = sample[(sample.gene == row["gene"])
                           & (sample.protein_change == row["protein_change"])]
                if len(m) == 0:
                    return None
                src_row = m.iloc[0]
                rules = run_rules_on_row(src_row)
                tav = tavtigian_score(rules)
                verdict = adjudicate(rules, tav, verifier=None,
                                     gene=row["gene"], variant=row["protein_change"],
                                     llm_client=llm)
                return (i, {
                    "gene": row["gene"], "protein_change": row["protein_change"],
                    "adjudicator_class": verdict.get("final_classification"),
                    "adjudicator_ratified": verdict.get("ratified"),
                    "adjudicator_override_reason": verdict.get("override_reason"),
                    "adjudicator_caveats": verdict.get("caveats"),
                })
            except Exception as e:
                return (i, {
                    "gene": row["gene"], "protein_change": row["protein_change"],
                    "adjudicator_class": "error",
                    "adjudicator_ratified": True,
                    "adjudicator_override_reason": str(e)[:120],
                    "adjudicator_caveats": "",
                })

        a_t_start = time.time()
        a_completed = 0
        with ThreadPoolExecutor(max_workers=AUDIT_WORKERS) as pool:
            futures = {
                pool.submit(_adjud_one, (orig_i, row)): orig_i
                for orig_i, row in zip(remaining_a["index"].tolist(),
                                       remaining_a.to_dict("records"))
            }
            for fut in as_completed(futures):
                result = fut.result()
                if result is None:
                    continue
                orig_i, rec = result
                with a_lock:
                    a_records.append(rec)
                    a_completed += 1
                    final_class = rec.get("adjudicator_class")
                    if final_class and final_class != "error":
                        existing.loc[orig_i, "class_adjudicated"] = final_class
                    if a_completed % 10 == 0 or a_completed == len(remaining_a):
                        elapsed = time.time() - a_t_start
                        rate = a_completed / max(elapsed, 1)
                        eta = (len(remaining_a) - a_completed) / max(rate, 0.001) / 60
                        print(f"  [adjudicator {a_completed}/{len(remaining_a)}] "
                              f"{rec['gene']} {rec['protein_change']}: "
                              f"{final_class or 'err'}  (ETA {eta:.1f} min)",
                              flush=True)
                    if len(a_records) % AUDIT_CHECKPOINT_EVERY == 0:
                        pd.DataFrame(a_records).to_parquet(a_sidecar, index=False)
                        existing.to_parquet(out_path, index=False)
                        print(f"  [CHECKPOINT] saved {len(a_records)} adjudicator "
                              f"records + main parquet", flush=True)
        # Final adjudicator save
        if a_records:
            pd.DataFrame(a_records).to_parquet(a_sidecar, index=False)
        existing.to_parquet(out_path, index=False)
        print(f"  Adjudicator complete: {len(a_records)} verdicts written.",
              flush=True)


def row_to_result(row, rules_with_agent, rules_baseline, agent_meta,
                  trigger_reason: str = "vus") -> dict:
    agg_a = tavtigian_score(rules_with_agent)
    agg_b = tavtigian_score(rules_baseline)
    meta = agent_meta[0] if agent_meta else {}

    ps3 = rules_with_agent.get("PS3")
    bs3 = rules_with_agent.get("BS3")
    ps4 = rules_with_agent.get("PS4")
    pp4_hl = rules_with_agent.get("PP4_HL_mech")
    bp4_hl = rules_with_agent.get("BP4_HL_mech")

    return {
        "gene": row.gene,
        "protein_change": row.protein_change,
        "aa_pos": int(row.aa_pos),
        "y": int(row.y),
        "tier": meta.get("tier", "none"),
        "trigger_reason": trigger_reason,
        "ps3_strength": ps3.strength if ps3 else "none",
        "bs3_strength": bs3.strength if bs3 else "none",
        "ps4_strength": ps4.strength if ps4 else "none",
        "pp4_hl_mech_strength": pp4_hl.strength if (pp4_hl and pp4_hl.triggered) else "none",
        "bp4_hl_mech_strength": bp4_hl.strength if (bp4_hl and bp4_hl.triggered) else "none",
        "net_pts_baseline": agg_b.get("net_pts", 0),
        "net_pts_with_agent": agg_a.get("net_pts", 0),
        "class_baseline": agg_b["classification"],
        "class_with_agent": agg_a["classification"],
        "changed": agg_a["classification"] != agg_b["classification"],
        "pmids_used": ",".join(meta.get("pmids_used", [])[:10]),
        "retrieval_time_s": meta.get("retrieval_time_s", 0.0),
        "llm_time_s": meta.get("llm_time_s", 0.0),
        # Structured LLM output preserved (was previously dropped).
        "llm_rationale": meta.get("llm_rationale", ""),
        "llm_pmids_cited": ",".join(meta.get("llm_pmids_cited") or []),
        "llm_assay_type": meta.get("llm_assay_type"),
        "llm_or_or_effect_size": str(meta.get("llm_or_or_effect_size") or ""),
        "llm_controls_adequate": meta.get("llm_controls_adequate"),
        "llm_n_replicates": str(meta.get("llm_n_replicates") or ""),
        "llm_n_probands": str(meta.get("llm_n_probands") or ""),
        "llm_label_leak_stripped": bool(meta.get("llm_label_leak_stripped", False)),
        "llm_dl_vetoed": bool(meta.get("llm_dl_vetoed", False)),
    }


def main(split: str = "val_temporal_extended", n_variants: int = 500):
    # Temporal-clean publication-date filter for LLM retrieval. For the
    # val_temporal_extended split (variants LastEvaluated >= 2024-01-01),
    # restrict PubMed / PMC / DVD PMID retrieval to publications STRICTLY
    # BEFORE 2024-01-01. This prevents LLM exposure to papers that may
    # reference the post-cutoff ClinVar classification of the test variant.
    # For non-temporal splits no pubdate filter is applied.
    maxdate = "2023/12/31" if split == "val_temporal_extended" else None
    # Load the enriched split. For temporal-split validation
    # (val_temporal_extended), use the temporal-clean PS1/PM5 reference
    # (P/LP reference filtered to LastEvaluated < 2024-01-01) to avoid
    # leakage through contemporaneous ClinVar P/LP classifications
    # at the same residue. See step1_enrich/pipeline.py step_temporal().
    # Prefer the HHL-merged parquet (HL multi-task PLM signals joined).
    # Fall back to the legacy enriched parquet if the merge has not run.
    # See step1_enrich/pipeline.py step_hhl() + scripts/02_merge.py.
    if split == "val_temporal_extended":
        cand_paths = [
            CACHE / f"enriched_{split}_with_hhl_and_clean_predictors.parquet",
            CACHE / f"enriched_{split}_temporal_clean_with_hhl.parquet",
            CACHE / f"enriched_{split}_temporal_clean.parquet",
            CACHE / f"enriched_{split}_with_hhl.parquet",
            CACHE / f"enriched_{split}.parquet",
        ]
    else:
        cand_paths = [
            CACHE / f"enriched_{split}_with_hhl_and_clean_predictors.parquet",
            CACHE / f"enriched_{split}_with_hhl.parquet",
            CACHE / f"enriched_{split}_with_clean_predictors.parquet",
            CACHE / f"enriched_{split}.parquet",
        ]
    chosen = next((p for p in cand_paths if p.exists()), None)
    if chosen is None:
        raise FileNotFoundError(f"no enriched parquet found for {split}")
    print(f"Using enrichment: {chosen.name}", flush=True)
    if "_with_hhl" not in chosen.name:
        print("  WARNING: HHL multi-task PLM signals are NOT joined — "
              "PP4_HL_mech / BP4_HL_mech / DL veto will be no-ops. "
              "Run `python step1_enrich/run.py --all` then `python scripts/02_merge.py` first.",
              flush=True)
    df_all = pd.read_parquet(chosen)

    # De-duplicate val_dvd_strong against val_temporal_extended:
    # the two splits share 627 variants by construction (DVD strong-evidence
    # variants that are also in the post-2024 temporal split). For an
    # independent-dataset claim we must exclude the overlap when
    # val_dvd_strong is the evaluation target.
    if split == "val_dvd_strong":
        try:
            vt_path = CACHE / "enriched_val_temporal_extended.parquet"
            if vt_path.exists():
                vt = pd.read_parquet(vt_path)
                vt_keys = set(zip(vt.gene, vt.protein_change))
                before = len(df_all)
                df_all = df_all[~df_all.apply(
                    lambda r: (r.gene, r.protein_change) in vt_keys, axis=1
                )].reset_index(drop=True)
                print(f"Excluded {before - len(df_all)} variants overlapping "
                      f"with val_temporal_extended (keeping {len(df_all)})",
                      flush=True)
        except Exception as e:
            print(f"WARN: could not de-dup val_dvd_strong vs val_temporal: {e}",
                  flush=True)
    # Random sample with fixed seed so runs are reproducible AND balanced.
    # head(N) biases toward CSV ordering (heavy benign variants in large genes).
    if len(df_all) > n_variants:
        sample = df_all.sample(n=n_variants, random_state=42).reset_index(drop=True).copy()
    else:
        sample = df_all.copy()
    pos = int((sample.y == 1).sum())
    neg = int((sample.y == 0).sum())
    print(f"Running on {len(sample)} variants from {split} "
          f"(y=1: {pos}, y=0: {neg})", flush=True)

    out_path = CACHE / f"agent_run_{split}_{n_variants}.parquet"

    # Resume support
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        done_keys = set(zip(existing.gene, existing.protein_change))
        print(f"Resuming: {len(done_keys)} already processed", flush=True)
    else:
        existing = pd.DataFrame()
        done_keys = set()

    remaining = sample[~sample.apply(
        lambda r: (r.gene, r.protein_change) in done_keys, axis=1
    )]
    print(f"Remaining: {len(remaining)} variants", flush=True)

    if len(remaining) == 0:
        # Resume cache says everything is processed. Short-circuit Tier 2
        # but still allow verifier / adjudicator passes to run on the
        # existing parquet (audit-only mode).
        if ENABLE_VERIFIER or ENABLE_ADJUDICATOR:
            print("(Audit-only mode — Tier 2 already complete; running "
                  "verifier / adjudicator passes on existing data.)",
                  flush=True)
            llm = LLMClient()
            new_rows = []
            t_start = time.time()
            _run_audit_passes(existing, sample, out_path, llm, maxdate)
            print(f"\nAudit-only wall time: "
                  f"{(time.time() - t_start) / 60:.1f} min")
            return
        print("Nothing to do.")
        return

    llm = LLMClient()

    # ── Step 1: compute baseline classification for every remaining row.
    # The agent runs on:
    #   (a) variants with rule-engine VUS, OR
    #   (b) DEBATE cases — rule-engine LP/P/LB/B where the multi-task HL
    #       PLM strongly disagrees on pathogenicity. This expands LLM
    #       coverage from ~45% (VUS only) to ~60% by routing
    #       cross-modal disagreements through the literature evaluator.
    # Non-debate confident calls still skip the agent for cost efficiency.
    print("Computing baseline classifications (no LLM)...", flush=True)
    baseline_rows: list[dict] = []   # full record for non-VUS / non-debate
    trigger_rows: list[tuple[int, object, str]] = []   # (orig_idx, row, reason)
    for idx, (_, row) in enumerate(remaining.iterrows()):
        rules_base = run_rules_on_row(row)
        agg_b = tavtigian_score(rules_base)
        cls_b = agg_b["classification"]
        v = variant_from_row(row)
        if cls_b == "VUS":
            trigger_rows.append((idx, row, "vus"))
        elif is_dl_rule_disagreement(v, cls_b):
            trigger_rows.append((idx, row, f"dl_debate_{cls_b.replace(' ', '_')}"))
        else:
            # Agent not invoked: duplicate baseline into "with_agent" columns.
            pp4_hl = rules_base.get("PP4_HL_mech")
            bp4_hl = rules_base.get("BP4_HL_mech")
            baseline_rows.append({
                "gene": row.gene,
                "protein_change": row.protein_change,
                "aa_pos": int(row.aa_pos),
                "y": int(row.y),
                "tier": "skipped_non_vus",
                "trigger_reason": "skipped_confident",
                "ps3_strength": "none",
                "bs3_strength": "none",
                "ps4_strength": "none",
                "pp4_hl_mech_strength": pp4_hl.strength if (pp4_hl and pp4_hl.triggered) else "none",
                "bp4_hl_mech_strength": bp4_hl.strength if (bp4_hl and bp4_hl.triggered) else "none",
                "net_pts_baseline": agg_b.get("net_pts", 0),
                "net_pts_with_agent": agg_b.get("net_pts", 0),
                "class_baseline": cls_b,
                "class_with_agent": cls_b,
                "changed": False,
                "pmids_used": "",
                "retrieval_time_s": 0.0,
                "llm_time_s": 0.0,
                "llm_rationale": "",
                "llm_pmids_cited": "",
                "llm_assay_type": None,
                "llm_or_or_effect_size": "",
                "llm_controls_adequate": None,
                "llm_n_replicates": "",
                "llm_n_probands": "",
                "llm_label_leak_stripped": False,
                "llm_dl_vetoed": False,
            })
    n_vus = sum(1 for _, _, r in trigger_rows if r == "vus")
    n_debate = len(trigger_rows) - n_vus
    # Verifier scope: rule-engine P or B (high-stakes); skip LP / LB
    # which can be revisited cheaply via Tier 2 if the Tier 2 layer is
    # later widened. This halves verifier cost vs all-confident.
    verifier_targets = [
        r for r in baseline_rows
        if r["class_baseline"] in ("Pathogenic", "Benign")
    ] if ENABLE_VERIFIER else []
    n_verify = len(verifier_targets)

    # Adjudicator scope: variants whose class changed during pipeline.
    # Estimated as agent-running cohort × prior-run change-rate (~10 %).
    # This is a heuristic for the cost preview; exact count is known
    # post-hoc.
    n_adjudicate_est = (int(len(trigger_rows) * 0.12)
                        if ENABLE_ADJUDICATOR else 0)

    brnich_calls_per_variant = 2 if BRNICH_ENSEMBLE else 1
    n_brnich_calls = len(trigger_rows) * brnich_calls_per_variant
    cost_brnich = n_brnich_calls * COST_PER_BRNICH_CALL
    cost_verify = n_verify * COST_PER_AUX_CALL
    cost_adjud = n_adjudicate_est * COST_PER_AUX_CALL
    cost_total = cost_brnich + cost_verify + cost_adjud

    print(f"  Baseline VUS (Brnich will run):             {n_vus}", flush=True)
    print(f"  DL/rule debate (Brnich will run):           {n_debate}", flush=True)
    print(f"  Confident non-debate (Brnich skipped):      {len(baseline_rows)}",
          flush=True)
    print(f"\n=== LLM call budget ===", flush=True)
    print(f"  Brnich calls/variant (V2-only / ensemble):  "
          f"{brnich_calls_per_variant} ({'ensemble' if BRNICH_ENSEMBLE else 'V2-only'})",
          flush=True)
    print(f"  Brnich total calls:                         "
          f"{n_brnich_calls}    (≈${cost_brnich:.2f})", flush=True)
    if ENABLE_VERIFIER:
        print(f"  Verifier (P/B confident only):              "
              f"{n_verify}    (≈${cost_verify:.2f})", flush=True)
    if ENABLE_ADJUDICATOR:
        print(f"  Adjudicator (changed-state, ~12% est):      "
              f"~{n_adjudicate_est}    (≈${cost_adjud:.2f})", flush=True)
    print(f"  ESTIMATED TOTAL:                            ≈${cost_total:.2f}",
          flush=True)
    if DRY_RUN:
        print("\n[DRY_RUN=1] exiting without making any LLM calls.",
              flush=True)
        return

    # ── Step 2: write baseline_rows immediately (cheap rows).
    if baseline_rows:
        combined = pd.concat([existing, pd.DataFrame(baseline_rows)],
                             ignore_index=True)
        combined.to_parquet(out_path, index=False)
        existing = combined
        print(f"  [CHECKPOINT] saved {len(combined)} baseline rows "
              f"(non-VUS)", flush=True)

    # ── Step 3: process VUS variants in parallel with ThreadPoolExecutor.
    total_done = len(done_keys) + len(baseline_rows)
    t_start = time.time()
    lock = threading.Lock()
    new_rows: list[dict] = []

    def _process_one(payload):
        idx, row, trigger_reason = payload
        t0 = time.time()
        try:
            rules_base = run_rules_on_row(row)
            agent_meta: list = []
            rules_ag = run_rules_on_row(row, with_agent=True,
                                        llm_client=llm, agent_meta=agent_meta,
                                        maxdate=maxdate)
            rec = row_to_result(row, rules_ag, rules_base, agent_meta,
                                trigger_reason=trigger_reason)
        except Exception as e:
            rec = {
                "gene": row.gene, "protein_change": row.protein_change,
                "aa_pos": int(row.aa_pos), "y": int(row.y),
                "tier": "error", "trigger_reason": trigger_reason,
                "ps3_strength": "none", "bs3_strength": "none",
                "ps4_strength": "none",
                "pp4_hl_mech_strength": "none",
                "bp4_hl_mech_strength": "none",
                "net_pts_baseline": 0, "net_pts_with_agent": 0,
                "class_baseline": "VUS", "class_with_agent": "VUS",
                "changed": False, "pmids_used": "",
                "retrieval_time_s": 0.0, "llm_time_s": 0.0,
                "llm_rationale": "", "llm_pmids_cited": "",
                "llm_assay_type": None, "llm_or_or_effect_size": "",
                "llm_controls_adequate": None, "llm_n_replicates": "",
                "llm_n_probands": "", "llm_label_leak_stripped": False,
                "llm_dl_vetoed": False,
                "error_msg": str(e)[:120],
            }
        rec["_t_variant_s"] = round(time.time() - t0, 1)
        return rec

    print(f"Dispatching {len(trigger_rows)} variants across "
          f"{N_WORKERS} workers (VUS + DL-debate)...", flush=True)

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(_process_one, p): p for p in trigger_rows}
        completed = 0
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                new_rows.append(rec)
                total_done += 1
                completed += 1
                elapsed = time.time() - t_start
                rate = completed / max(elapsed, 1)
                eta = (len(trigger_rows) - completed) / max(rate, 0.001) / 60
                arrow = (" → " + rec["class_with_agent"]
                         if rec.get("changed") else "")
                print(f"[{total_done}/{n_variants}] "
                      f"{rec['gene']} {rec['protein_change']} "
                      f"T{rec['tier']} {rec['class_baseline']}{arrow} "
                      f"({rec.pop('_t_variant_s', 0)}s, ETA {eta:.1f}min)",
                      flush=True)

                # Checkpoint inside lock to avoid concurrent writes.
                if len(new_rows) >= CHECKPOINT_EVERY:
                    combined = pd.concat(
                        [existing, pd.DataFrame(new_rows)], ignore_index=True)
                    combined.to_parquet(out_path, index=False)
                    existing = combined
                    new_rows = []
                    print(f"  [CHECKPOINT] saved {len(combined)} rows to "
                          f"{out_path.name}", flush=True)

    # Final save
    if new_rows:
        combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
        combined.to_parquet(out_path, index=False)
        existing = combined

    # ── Steps 4 & 5 (optional): verifier and adjudicator audit passes.
    # Factored into _run_audit_passes so audit-only mode can call the
    # same code without re-running Tier 2.
    if ENABLE_VERIFIER or ENABLE_ADJUDICATOR:
        _run_audit_passes(existing, sample, out_path, llm, maxdate)

    print(f"\n═══ DONE ═══")
    print(f"Total: {len(existing)} variants")
    print(f"Output: {out_path}")
    print(f"Wall time: {(time.time() - t_start)/60:.1f} min")

    # Quick summary
    df = existing
    tier1 = (df.tier == "1").sum()
    tier2 = (df.tier == "2").sum()
    none = (df.tier == "none").sum()
    changed = df.changed.sum() if "changed" in df.columns else 0
    print(f"Tier 1: {tier1}  Tier 2: {tier2}  No evidence: {none}")
    print(f"Classification changed: {changed}/{len(df)}")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val_temporal_extended"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    main(split, n)
