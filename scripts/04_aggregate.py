"""
scripts/04_aggregate.py — Step 4: 重聚合 (PP3/BP4 激活)

INPUT (per split):
  data/cache/enriched_<split>_with_hhl_and_clean_predictors.parquet  (重新跑规则用)
  data/cache/agent_run_<split>_*_mech_aware_v2.parquet               (Step 3 的 LLM 评分)

OUTPUT (per split):
  data/cache/agent_run_<split>_*_v3_pp3_active.parquet
  ↑ 当前最新实验数字来源

跑法:
  python scripts/04_aggregate.py

干啥:
  1. 跑规则引擎 (这次 PP3/BP4 能 fire,因为干净预测器已 join)
  2. 复用 Step 3 已经评好的 LLM PS3/BS3/PS4 strengths (不调 LLM,不花钱)
  3. 把 LLM strengths 当 RuleResult 加进去
  4. 重算 Tavtigian 总分 → 最终分类
  5. stdout 打印每个 split 的 sens / FP / FN

为啥要这一步?(设计 smell)
  早期 Step 3 跑过一次时干净预测器没 join,PP3/BP4 没 fire。
  LLM 已经花钱跑了不想再跑,所以写了这个"复用 LLM 评分,只重算规则"的 step。
  正常应该合并到 Step 3 — 见 CODE_MAP §6 B1。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rules.context import RuleResult, variant_from_row  # noqa: E402
from src.rules.hl_vcep_engine import (  # noqa: E402
    STRENGTH_POINTS, BENIGN_RULES, run_rules,
    _maybe_suppress_bp4_hl_mech_no_cofire, tavtigian_score,
)

CACHE = ROOT / "data" / "cache"

SPLITS = [
    # (split_name, agent_run_v2_filename)
    ("val_temporal_extended", "agent_run_val_temporal_extended_1885_llm_lit_v2.parquet"),
    ("val_holdgene_otof", "agent_run_val_holdgene_otof_205_mech_aware_v2.parquet"),
    ("val_dvd_strong", "agent_run_val_dvd_strong_1000_mech_aware_v2.parquet"),
]


PLP = ("Likely pathogenic", "Pathogenic")
BLB = ("Likely benign", "Benign")


def _strength_or_none(val) -> str:
    if pd.isna(val) or val is None or val == "" or val == "none":
        return "none"
    return str(val)


def _make_rule(name: str, strength: str) -> RuleResult:
    triggered = strength != "none"
    return RuleResult(name, triggered, strength, "from LLM v2 grade")


def reclassify_split(split: str, agent_run_filename: str) -> dict:
    enriched_path = CACHE / f"enriched_{split}_with_hhl_and_clean_predictors.parquet"
    agent_path = CACHE / agent_run_filename
    if not enriched_path.exists():
        return {"err": f"no enriched: {enriched_path}"}
    if not agent_path.exists():
        return {"err": f"no agent run: {agent_path}"}

    df = pd.read_parquet(enriched_path)
    agent = pd.read_parquet(agent_path)

    # build LLM grade lookup
    llm_lookup = {}
    for _, r in agent.iterrows():
        key = (r["gene"], r["protein_change"])
        llm_lookup[key] = (
            _strength_or_none(r.get("ps3_strength")),
            _strength_or_none(r.get("bs3_strength")),
            _strength_or_none(r.get("ps4_strength")),
        )

    # Optional dedup for val_dvd_strong against val_temporal — replicate
    # the production behaviour in run_agent_full.py.
    if split == "val_dvd_strong":
        vt = pd.read_parquet(CACHE / "enriched_val_temporal_extended_with_hhl.parquet")
        vt_keys = set(zip(vt.gene, vt.protein_change))
        before = len(df)
        df = df[~df.apply(lambda r: (r.gene, r.protein_change) in vt_keys, axis=1)].reset_index(drop=True)
        print(f"  dedup: {before} → {len(df)}")
        # also subsample the same 1000 indices the v2 run used: we do NOT
        # have the seed used by v2; instead we restrict to the variants
        # present in the v2 agent run.
        v2_keys = set(zip(agent.gene, agent.protein_change))
        before = len(df)
        df = df[df.apply(lambda r: (r.gene, r.protein_change) in v2_keys, axis=1)].reset_index(drop=True)
        print(f"  align to v2 sample: {before} → {len(df)}")
    elif split == "val_temporal_extended":
        v2_keys = set(zip(agent.gene, agent.protein_change))
        before = len(df)
        df = df[df.apply(lambda r: (r.gene, r.protein_change) in v2_keys, axis=1)].reset_index(drop=True)
        if before != len(df):
            print(f"  align to v2 sample: {before} → {len(df)}")
    elif split == "val_holdgene_otof":
        v2_keys = set(zip(agent.gene, agent.protein_change))
        before = len(df)
        df = df[df.apply(lambda r: (r.gene, r.protein_change) in v2_keys, axis=1)].reset_index(drop=True)
        if before != len(df):
            print(f"  align to v2 sample: {before} → {len(df)}")

    rows = []
    for _, row in df.iterrows():
        v = variant_from_row(row)
        results = run_rules(v, with_agent=False)

        # Stack LLM grades from existing v2 run
        key = (row["gene"], row["protein_change"])
        if key in llm_lookup:
            ps3_s, bs3_s, ps4_s = llm_lookup[key]
            results["PS3"] = _make_rule("PS3", ps3_s)
            results["BS3"] = _make_rule("BS3", bs3_s)
            results["PS4"] = _make_rule("PS4", ps4_s)

        # Now classify with all rules including LLM-stacked
        score = tavtigian_score(results)

        # Also compute "rule-engine + HHL prior, no PP3/BP4, no LLM"
        # (= what production currently reports as rule-engine baseline)
        rule_only_results = {k: r for k, r in results.items() if k not in ("PS3", "BS3", "PS4")}
        # Strip PP3/BP4 to recreate the "PP3/BP4 dormant" baseline
        baseline_results = {k: r for k, r in rule_only_results.items() if k not in ("PP3", "BP4")}
        baseline_score = tavtigian_score(baseline_results)
        # rule_only with PP3/BP4 active (no LLM)
        rule_pp3_score = tavtigian_score(rule_only_results)

        rows.append(dict(
            gene=row["gene"],
            protein_change=row["protein_change"],
            y=row["y"],
            cls_baseline_no_pp3=baseline_score["classification"],   # current production rule-only
            cls_with_pp3_no_llm=rule_pp3_score["classification"],   # rule + active PP3/BP4
            cls_with_pp3_with_llm=score["classification"],          # full v3
            net_baseline_no_pp3=baseline_score["net_pts"],
            net_with_pp3_no_llm=rule_pp3_score["net_pts"],
            net_with_pp3_with_llm=score["net_pts"],
            pp3_fired=results["PP3"].triggered,
            pp3_strength=results["PP3"].strength,
            bp4_fired=results["BP4"].triggered,
            bp4_strength=results["BP4"].strength,
        ))

    out = pd.DataFrame(rows)

    def stat(col: str) -> dict:
        plp = out[col].isin(PLP)
        blb = out[col].isin(BLB)
        y1 = out.y == 1
        y0 = out.y == 0
        return dict(
            n=len(out),
            sens_n=int((y1 & plp).sum()),
            n_y1=int(y1.sum()),
            n_y0=int(y0.sum()),
            fp=int((y0 & plp).sum()),
            fn=int((y1 & blb).sum()),
        )

    s_baseline = stat("cls_baseline_no_pp3")
    s_pp3 = stat("cls_with_pp3_no_llm")
    s_full = stat("cls_with_pp3_with_llm")

    print(f"\n=== {split} (N={len(out)}, y=1: {s_full['n_y1']}, y=0: {s_full['n_y0']}) ===")
    for label, s in [
        ("rule alone (PP3 dormant) — current prod", s_baseline),
        ("rule + active PP3/BP4 (no LLM)         ", s_pp3),
        ("rule + active PP3/BP4 + LLM (v3)       ", s_full),
    ]:
        sens_pct = 100.0 * s["sens_n"] / max(1, s["n_y1"])
        print(
            f"  {label}  sens={s['sens_n']}/{s['n_y1']}={sens_pct:5.1f}%  "
            f"FP={s['fp']}/{s['n_y0']}  FN={s['fn']}/{s['n_y1']}"
        )

    out_name = agent_run_filename.replace(".parquet", "_v3_pp3_active.parquet")
    out_path = CACHE / out_name
    out.to_parquet(out_path, index=False)
    print(f"  → {out_path.name}")
    return {"split": split, "baseline": s_baseline, "pp3": s_pp3, "full": s_full}


def main():
    for split, fn in SPLITS:
        reclassify_split(split, fn)


if __name__ == "__main__":
    main()
