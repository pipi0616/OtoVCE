"""
step1_enrich/pipeline.py — Step 1: 数据富化(6 个子步骤合并)

完整 I/O 表见 step1_enrich/README.md。简版:

INPUT  (外部, hearing/ 项目, 路径在 config.yaml):
  hearing/data/external/dvd_all_curated.csv          DVD 248K HHL 变体目录
  hearing/data/external/baselines/myvariant_scores.csv  myvariant 缓存
  hearing/data/external/gnomad_v4_constraint.tsv     gnomAD v4 constraint
  hearing/data/external/uniprot/*.json (×167)        UniProt 蛋白条目
  hearing/data/splits/<split>.csv                    5 个 split 变体列表
  hearing/data/clinvar_hhl_all.csv                   ClinVar HHL 子集
  hearing/phase4v3_results/preds/*.csv               HHL PLM 6 列预测

FINAL OUTPUT(用户层面唯一可见的输出):
  step1_enrich/outputs/enriched_<split>.csv
    一份 CSV per split,包含变体所有富化字段(规则引擎用的全部列)。

INTERNAL OUTPUTS(中间产物,debug 用,可忽略):
  data/cache/enriched_<split>.parquet                 Step 1.1
  data/cache/enriched_<split>_dom.parquet             Step 1.2
  data/cache/enriched_<split>_dom_ps1.parquet         Step 1.3
  data/cache/enriched_val_temporal_extended_temporal_clean.parquet  Step 1.4
  data/cache/enriched_<split>_with_hhl.parquet        Step 1.5
  data/cache/enriched_<split>_with_clean_predictors.parquet  Step 1.6

跑法:
  python -m step1_enrich.pipeline --check                  只验证输入(不跑)
  python -m step1_enrich.pipeline --all                    跑全部 7 步
  python -m step1_enrich.pipeline --step domains           只跑某一步
  python -m step1_enrich.pipeline --step ps1_pm5 --split val_temporal_extended
  python -m step1_enrich.pipeline --all --skip clean_predictors    跳过最慢的一步
  python -m step1_enrich.pipeline --step consolidate_csv --split val_holdgene_otof
                                                          只重生成 CSV(不重跑富化)

Step 名(顺序):
  enrich → domains → ps1_pm5 → temporal → hhl → clean_predictors → consolidate_csv
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from step1_enrich.utils import (
    AA_3TO1, banner, extract_protein_change, get_logger, infer_consequence,
    is_missense_pc, is_plp_string, load_config, parse_pos_fallback,
    parse_pos_from_pc, require_input,
)

CFG = load_config()
PATHS = CFG["paths"]
SPLITS = CFG["splits"]
log = get_logger("enrich")


# ═══════════════════════════════════════════════════════════════════════
# Step 1.1 — 基础富化 (DVD + myvariant + gnomAD constraint + consequence)
# ═══════════════════════════════════════════════════════════════════════

def _load_dvd_lookup() -> pd.DataFrame:
    """DVD CSV → (gene, aa_pos, protein_change) 索引的 MAF/REVEL/CADD 表。"""
    dvd = pd.read_csv(
        PATHS["hearing_data"] / "external/dvd_all_curated.csv",
        low_memory=False,
        usecols=["gene", "hgvs_p", "protein_pos", "revel", "cadd_phred",
                 "overall_max_maf", "maf_source", "consequence", "pmid"],
    )
    dvd["protein_change_pars"] = dvd["hgvs_p"].apply(extract_protein_change)
    dvd = dvd.dropna(subset=["gene", "protein_change_pars", "protein_pos"])

    # 优先从 protein_change 解析位置(definitive),fallback 到 protein_pos
    dvd["aa_pos"] = dvd["protein_change_pars"].apply(parse_pos_from_pc)
    missing = dvd["aa_pos"].isna()
    if missing.any():
        dvd.loc[missing, "aa_pos"] = (
            dvd.loc[missing, "protein_pos"].apply(parse_pos_fallback)
        )
    dvd = dvd.dropna(subset=["aa_pos"]).copy()
    dvd["aa_pos"] = dvd["aa_pos"].astype(int)
    dvd = dvd.rename(columns={
        "overall_max_maf": "dvd_maf", "maf_source": "dvd_maf_source",
        "revel": "dvd_revel", "cadd_phred": "dvd_cadd", "pmid": "dvd_pmids",
    })

    def _join_pmids(s: pd.Series) -> str:
        vals: set[str] = set()
        for v in s.dropna():
            for p in str(v).replace(",", ";").split(";"):
                p = p.strip()
                if p:
                    vals.add(p)
        return ";".join(sorted(vals)) if vals else pd.NA

    # 重复 key 用 max 聚合(保守 — MAF 高 = 良性,REVEL/CADD 高 = 致病的"证据强"方向)
    dvd = (dvd.groupby(
        ["gene", "aa_pos", "protein_change_pars"], as_index=False
    ).agg(
        dvd_maf=("dvd_maf", "max"),
        dvd_maf_source=("dvd_maf_source",
                        lambda s: s.dropna().iloc[0] if s.dropna().size else None),
        dvd_revel=("dvd_revel", "max"),
        dvd_cadd=("dvd_cadd", "max"),
        consequence=("consequence",
                     lambda s: s.dropna().iloc[0] if s.dropna().size else None),
        dvd_pmids=("dvd_pmids", _join_pmids),
    ))
    return dvd


def _load_myvariant_lookup() -> pd.DataFrame:
    """myvariant_scores.csv → 以 clinvar_id 为 key 的 MAF/REVEL/AM/CADD 表。"""
    mv = pd.read_csv(PATHS["hearing_data"] / "external/baselines/myvariant_scores.csv")
    mv["clinvar_id"] = pd.to_numeric(mv["clinvar_id"], errors="coerce")
    mv = mv.dropna(subset=["clinvar_id"]).copy()
    mv["clinvar_id"] = mv["clinvar_id"].astype(int)
    mv = mv.drop_duplicates(subset=["clinvar_id"], keep="first").rename(columns={
        "gnomad_af": "mv_gnomad_af", "revel": "mv_revel",
        "am_score": "mv_am_score", "am_rankscore": "mv_am_rankscore",
        "am_pred": "mv_am_pred", "cadd_phred": "mv_cadd",
    })
    return mv[["clinvar_id", "mv_gnomad_af", "mv_revel",
               "mv_am_score", "mv_am_rankscore", "mv_am_pred", "mv_cadd"]]


def _load_gene_constraint() -> pd.DataFrame:
    """gnomAD v4 gene constraint。优先 MANE-select 转录本。"""
    gc = pd.read_csv(
        PATHS["hearing_data"] / "external/gnomad_v4_constraint.tsv",
        sep="\t", low_memory=False,
        usecols=["gene", "mane_select",
                 "mis.z_score", "mis.oe", "lof.pLI", "lof.oe"],
    )
    gc = gc.sort_values(["gene", "mane_select"], ascending=[True, False])
    gc = gc.drop_duplicates(subset=["gene"], keep="first").rename(columns={
        "mis.z_score": "gene_mis_z", "mis.oe": "gene_mis_oe",
        "lof.pLI": "gene_lof_pLI", "lof.oe": "gene_lof_oe",
    })
    n_no_mane = (~gc["mane_select"]).sum() if "mane_select" in gc.columns else 0
    if n_no_mane > 0:
        log.info(f"  {n_no_mane} 个 gene 没有 MANE-select,用首行 fallback")
    return gc[["gene", "gene_mis_z", "gene_mis_oe", "gene_lof_pLI", "gene_lof_oe"]]


def step_enrich(split: str) -> Path:
    """Step 1.1: 基础富化。"""
    out = PATHS["cache"] / f"enriched_{split}.parquet"
    log.info(f"  [{split}] 加载 DVD / myvariant / gnomAD constraint ...")
    dvd = _load_dvd_lookup()
    mv = _load_myvariant_lookup()
    gc = _load_gene_constraint()
    log.info(f"  [{split}] DVD={len(dvd)}, MV={len(mv)}, GC={len(gc)} genes")

    # 加载 split CSV
    split_csv = PATHS["hearing_data"] / f"splits/{split}.csv"
    require_input(split_csv, f"split CSV 不存在,检查 hearing/data/splits/{split}.csv")
    df = pd.read_csv(split_csv)

    # Merge DVD by (gene, aa_pos, protein_change)
    df_m = df.merge(
        dvd, how="left",
        left_on=["gene", "aa_pos", "protein_change"],
        right_on=["gene", "aa_pos", "protein_change_pars"],
    )

    # Merge myvariant by ClinVar variation_id (if available)
    cv_col = next((c for c in ("VariationID", "variation_id") if c in df_m.columns), None)
    if cv_col:
        df_m[cv_col] = pd.to_numeric(df_m[cv_col], errors="coerce")
        df_m = df_m.merge(mv, how="left", left_on=cv_col, right_on="clinvar_id")
    else:
        for col in ["mv_gnomad_af", "mv_revel", "mv_am_score",
                    "mv_am_rankscore", "mv_am_pred", "mv_cadd"]:
            df_m[col] = pd.NA

    # 整合最终列(优先级: DVD > input-CSV > myvariant)
    def _combine(dvd_col, input_col, mv_col, name):
        dvd_s = df_m[dvd_col] if dvd_col in df_m.columns else pd.Series(pd.NA, index=df_m.index)
        inp_s = df_m[input_col] if input_col in df_m.columns else pd.Series(pd.NA, index=df_m.index)
        mv_s = df_m[mv_col] if mv_col in df_m.columns else pd.Series(pd.NA, index=df_m.index)
        if input_col in df_m.columns and dvd_col in df_m.columns:
            mask = dvd_s.notna() & inp_s.notna() & (dvd_s != inp_s)
            if mask.sum() > 0:
                log.debug(f"  [{name}] {mask.sum()} 个变体 DVD vs input-CSV 不一致 → 取 DVD")
        return dvd_s.combine_first(inp_s).combine_first(mv_s)

    df_m["final_maf"]   = _combine("dvd_maf",   "overall_max_maf", "mv_gnomad_af", "final_maf")
    df_m["final_revel"] = _combine("dvd_revel", "revel",           "mv_revel",     "final_revel")
    df_m["final_cadd"]  = _combine("dvd_cadd",  "cadd_phred",      "mv_cadd",      "final_cadd")
    df_m["final_am_score"] = df_m["mv_am_score"]
    df_m["final_am_pred"] = df_m["mv_am_pred"]

    # Merge gene constraint
    df_m = df_m.merge(gc, on="gene", how="left")

    # 推断 consequence
    df_m["consequence"] = df_m["protein_change"].apply(infer_consequence)

    df_m.to_parquet(out, index=False)
    n = len(df_m)
    log.info(f"  [{split}] ✓ 写出 {out.name} ({n} 行)")
    log.info(f"      MAF {100*df_m['final_maf'].notna().sum()/n:.0f}% / "
             f"REVEL {100*df_m['final_revel'].notna().sum()/n:.0f}% / "
             f"CADD {100*df_m['final_cadd'].notna().sum()/n:.0f}% / "
             f"AM {100*df_m['final_am_score'].notna().sum()/n:.0f}% / "
             f"constraint {100*df_m['gene_mis_z'].notna().sum()/n:.0f}%")
    return out


# ═══════════════════════════════════════════════════════════════════════
# Step 1.2 — UniProt domain 注释 (vectorized,提速 100×)
# ═══════════════════════════════════════════════════════════════════════

FUNCTIONAL_TYPES = {"Domain", "Region", "Active site", "Binding site", "Motif", "Site"}


def _build_domain_table() -> tuple[pd.DataFrame, dict[str, int]]:
    """解析 167 个 UniProt JSON,出一张 (gene, start, end, type, description) 表 +
    一个 gene → 蛋白长度 的 lookup(给 PVS1 NMD escape proxy 用)。"""
    files = sorted((PATHS["hearing_data"] / "external/uniprot").glob("*.json"))
    log.info(f"  解析 {len(files)} 个 UniProt JSON ...")
    rows = []
    gene_to_protein_length: dict[str, int] = {}
    for f in files:
        try:
            with open(f) as fh:
                data = json.load(fh)
        except Exception as e:
            log.warning(f"  ⚠️ {f.name}: {e}")
            continue
        gene = f.stem.split("_")[0]
        uniprot = data.get("primaryAccession", "")
        # 蛋白长度(NMD escape proxy 用,取 canonical isoform)
        seq_len = data.get("sequence", {}).get("length")
        if seq_len is not None:
            # 同一 gene 多个文件时取最长(canonical fallback)
            existing = gene_to_protein_length.get(gene, 0)
            if seq_len > existing:
                gene_to_protein_length[gene] = int(seq_len)
        for feat in data.get("features", []):
            ftype = feat.get("type")
            if ftype not in FUNCTIONAL_TYPES:
                continue
            loc = feat.get("location", {})
            start = loc.get("start", {}).get("value")
            end = loc.get("end", {}).get("value")
            if start is None or end is None:
                continue
            rows.append({
                "gene": gene, "uniprot": uniprot,
                "start": int(start), "end": int(end),
                "type": ftype, "description": feat.get("description", ""),
            })
    df = pd.DataFrame(rows)
    df["span"] = df["end"] - df["start"]
    log.info(f"  → {len(df)} 个功能特征行,{df.gene.nunique()} 个 gene; "
             f"{len(gene_to_protein_length)} 个 gene 抓到蛋白长度")
    return df, gene_to_protein_length


def _annotate_domains_vectorized(
    variants: pd.DataFrame, domains: pd.DataFrame
) -> pd.DataFrame:
    """Vectorized domain 注释。用 cross-join 在 gene 上,过滤 start<=pos<=end,
    取最小 span 的命中。

    比旧版 iterrows 快 ~100×。
    """
    # 如果输入已有旧版 in-place 加的列,先 drop(避免 merge 冲突)
    variants = variants.drop(
        columns=["in_domain", "domain_name", "domain_type"],
        errors="ignore",
    )

    v = variants[["gene", "aa_pos"]].drop_duplicates().copy()
    v["aa_pos"] = v["aa_pos"].astype(int)

    # 在 gene 上 cross-join,然后过滤
    j = v.merge(domains, on="gene", how="left")
    hit = j[(j["aa_pos"] >= j["start"]) & (j["aa_pos"] <= j["end"])].copy()
    # 每个 (gene, aa_pos) 取 span 最小的(更具体的特征)
    hit = hit.sort_values("span").drop_duplicates(["gene", "aa_pos"], keep="first")
    hit = hit[["gene", "aa_pos", "type", "description"]].rename(
        columns={"type": "domain_type", "description": "domain_name"}
    )

    # 把命中信息合回原 variants
    out = variants.merge(hit, on=["gene", "aa_pos"], how="left")
    out["in_domain"] = out["domain_type"].notna()
    return out


def step_domains(split: str) -> Path:
    """Step 1.2: 加 in_domain / domain_name / domain_type / protein_length /
    nmd_escape_proxy 列。

    `protein_length`: gene 的 canonical isoform 蛋白长度(来自 UniProt)
    `nmd_escape_proxy`: True 当 nonsense/frameshift 变体的 aa_pos 在
        蛋白末端 5% 以内 — 粗略代理 ACMG/SVI 规定的"last exon NMD escape"
        条件。proper 实现需要 MANE-select 外显子坐标(留 TODO)。
    """
    src = PATHS["cache"] / f"enriched_{split}.parquet"
    out = PATHS["cache"] / f"enriched_{split}_dom.parquet"
    require_input(src, f"先跑 step enrich (python -m step1_enrich.pipeline --step enrich --split {split})")

    domains, gene_lengths = _build_domain_table()
    df = pd.read_parquet(src)
    df2 = _annotate_domains_vectorized(df, domains)

    # ── 加蛋白长度 + NMD escape proxy ──
    df2["protein_length"] = df2["gene"].map(gene_lengths)

    # Isoform mismatch fix: UniProt canonical isoform may be shorter than
    # the transcript used by the variant data (eg. USH1C UniProt=552 vs
    # variant aa_pos=801 from longer NM_005709 transcript). When this
    # happens, our protein_length is wrong → nmd_escape_proxy ratio is
    # bogus → set protein_length to NaN to disable downstream calcs.
    # Long-term fix: switch to MANE-select transcript length (TODO).
    mask_overflow = df2["aa_pos"].astype(float) > df2["protein_length"].astype(float)
    n_overflow = int(mask_overflow.sum())
    if n_overflow > 0:
        bad_genes = df2.loc[mask_overflow, "gene"].unique().tolist()
        log.warning(
            f"  [{split}] ⚠️  {n_overflow} variants with aa_pos > UniProt "
            f"canonical length (isoform mismatch); setting protein_length "
            f"to NaN. Genes: {sorted(set(bad_genes))}"
        )
        df2.loc[mask_overflow, "protein_length"] = pd.NA

    # NMD escape proxy: nonsense / frameshift 在末端 5% 以内
    NMD_ESCAPE_THRESHOLD = 0.95
    null_consequences = {"nonsense", "frameshift"}
    is_null = df2["consequence"].isin(null_consequences)
    has_length = df2["protein_length"].notna()
    aa_pos_pct = df2["aa_pos"].astype(float) / df2["protein_length"].astype(float)
    df2["nmd_escape_proxy"] = (
        is_null & has_length & (aa_pos_pct > NMD_ESCAPE_THRESHOLD)
    ).fillna(False).astype(bool)

    df2.to_parquet(out, index=False)
    n_dom = df2["in_domain"].sum()
    n_with_len = df2["protein_length"].notna().sum()
    n_nmd = df2["nmd_escape_proxy"].sum()
    n_null = is_null.sum()
    log.info(f"  [{split}] ✓ 写出 {out.name} ({n_dom}/{len(df2)} = "
             f"{100*n_dom/len(df2):.1f}% 在功能域内; "
             f"protein_length 覆盖 {n_with_len}/{len(df2)} "
             f"[overflow filtered: {n_overflow}]; "
             f"nmd_escape_proxy {n_nmd}/{n_null} null variants)")
    return out


# ═══════════════════════════════════════════════════════════════════════
# Step 1.3 — PS1/PM5 (vectorized)
# ═══════════════════════════════════════════════════════════════════════

def _load_plp_reference(cutoff_date: str | None = None) -> pd.DataFrame:
    """ClinVar HHL P/LP 集合,过滤到 missense-only。"""
    cv = pd.read_csv(PATHS["hearing_data"] / "clinvar_hhl_all.csv")
    plp = cv[cv["ClinicalSignificance"].apply(is_plp_string)].copy()
    n_raw = len(plp)
    plp = plp[plp["protein_change"].apply(is_missense_pc)].copy()
    log.info(f"  [PS1/PM5 ref] 过滤到 missense P/LP: {len(plp)}/{n_raw}")

    if cutoff_date is not None:
        plp["last_eval_dt"] = pd.to_datetime(
            plp["LastEvaluated"], format="%b %d, %Y", errors="coerce"
        )
        cutoff = pd.Timestamp(cutoff_date)
        before = plp["last_eval_dt"] < cutoff
        unparsed = plp["last_eval_dt"].isna()
        keep = before | unparsed
        log.info(f"  [temporal cutoff < {cutoff_date}] 保留 {before.sum()} 已知日期 + "
                 f"{unparsed.sum()} 未解析 / 丢弃 {(~keep).sum()} 后置")
        plp = plp[keep].copy()

    return plp[["gene", "protein_change", "aa_pos", "VariationID"]].drop_duplicates()


def _annotate_ps1_pm5_vectorized(
    variants: pd.DataFrame, plp: pd.DataFrame
) -> pd.DataFrame:
    """Vectorized PS1/PM5/PM5_Strong 注释。

    思路:
      1. 在 (gene, aa_pos) 上 inner-join variants 和 plp,得到所有"同位置 P/LP"的对
      2. 排除 self-match
      3. groupby (gene, aa_pos) 数 same / different protein_change
    """
    # 如果输入已有旧版 in-place 加的 PS1/PM5 列,先 drop
    variants = variants.drop(
        columns=["PS1", "PM5", "PM5_Strong"],
        errors="ignore",
    )

    cv_col = next((c for c in ("VariationID", "variation_id") if c in variants.columns), None)
    v = variants.copy()
    if cv_col is None:
        v["__own_vid"] = pd.NA
    else:
        v["__own_vid"] = pd.to_numeric(v[cv_col], errors="coerce")

    # join 所有同位置的 P/LP reference
    j = v[["gene", "aa_pos", "protein_change", "__own_vid"]].merge(
        plp.rename(columns={"protein_change": "ref_pc",
                            "VariationID": "ref_vid"}),
        on=["gene", "aa_pos"], how="left",
    )

    # 排除 self-match(自己的 P/LP 记录不算 reference)
    j["ref_vid"] = pd.to_numeric(j["ref_vid"], errors="coerce")
    same_pc = j["protein_change"] == j["ref_pc"]
    same_vid = (
        j["__own_vid"].notna()
        & j["ref_vid"].notna()
        & (j["__own_vid"] == j["ref_vid"])
    )
    is_self = same_pc & (same_vid | j["__own_vid"].isna())
    j = j[~is_self].copy()

    # 按 (gene, protein_change) 聚合
    # PS1 = 至少 1 条 ref 的 protein_change == 自己的 protein_change(不同 VariationID)
    # PM5 = 至少 1 个 distinct protein_change != 自己的
    # PM5_Strong = >= 2 个 distinct protein_change != 自己的
    j["is_same_pc"] = j["protein_change"] == j["ref_pc"]
    j["is_diff_pc"] = (j["protein_change"] != j["ref_pc"]) & j["ref_pc"].notna()

    grp = j.groupby(["gene", "aa_pos", "protein_change"], dropna=False)
    flags = pd.DataFrame({
        "PS1": grp["is_same_pc"].any(),
        "PM5": grp["is_diff_pc"].any(),
        "PM5_Strong": grp.apply(
            lambda g: g.loc[g["is_diff_pc"], "ref_pc"].nunique() >= 2,
            include_groups=False,
        ),
    }).reset_index()

    # merge 回原表
    out = variants.merge(flags, on=["gene", "aa_pos", "protein_change"], how="left")
    # 显式走 object→bool 路径,避免 pandas 2.x FutureWarning
    out["PS1"] = out["PS1"].fillna(False).infer_objects(copy=False).astype(bool)
    out["PM5"] = out["PM5"].fillna(False).infer_objects(copy=False).astype(bool)
    out["PM5_Strong"] = out["PM5_Strong"].fillna(False).infer_objects(copy=False).astype(bool)
    return out


def step_ps1_pm5(split: str) -> Path:
    """Step 1.3: 加 PS1 / PM5 / PM5_Strong 列。"""
    src = PATHS["cache"] / f"enriched_{split}_dom.parquet"
    out = PATHS["cache"] / f"enriched_{split}_dom_ps1.parquet"
    require_input(src, f"先跑 step domains (python -m step1_enrich.pipeline --step domains --split {split})")

    plp = _load_plp_reference()
    df = pd.read_parquet(src)
    df2 = _annotate_ps1_pm5_vectorized(df, plp)
    df2.to_parquet(out, index=False)
    n = len(df2)
    log.info(f"  [{split}] ✓ 写出 {out.name}  "
             f"PS1={df2['PS1'].sum()} ({100*df2['PS1'].sum()/n:.1f}%)  "
             f"PM5={df2['PM5'].sum()} ({100*df2['PM5'].sum()/n:.1f}%)  "
             f"PM5_Strong={df2['PM5_Strong'].sum()} ({100*df2['PM5_Strong'].sum()/n:.1f}%)")
    return out


# ═══════════════════════════════════════════════════════════════════════
# Step 1.4 — temporal-clean PS1/PM5 (仅 val_temporal_extended)
# ═══════════════════════════════════════════════════════════════════════

def step_temporal(split: str = None) -> Path:
    """Step 1.4: val_temporal_extended 用 < cutoff 的 ClinVar 重算 PS1/PM5。"""
    target = CFG["temporal"]["source_split"]
    cutoff = CFG["temporal"]["cutoff_date"]
    if split and split != target:
        log.info(f"  [{split}] 跳过 — temporal 步骤只对 {target}")
        return None

    src = PATHS["cache"] / f"enriched_{target}_dom.parquet"  # 用 dom 后的版本
    out = PATHS["cache"] / f"enriched_{target}_temporal_clean.parquet"
    require_input(src, f"先跑 step domains --split {target}")

    plp_pre = _load_plp_reference(cutoff_date=cutoff)
    df = pd.read_parquet(src)
    df = df.drop(columns=["PS1", "PM5", "PM5_Strong"], errors="ignore")
    df2 = _annotate_ps1_pm5_vectorized(df, plp_pre)
    df2.to_parquet(out, index=False)
    n = len(df2)
    log.info(f"  [{target}] ✓ 写出 {out.name} (temporal-clean,cutoff < {cutoff})  "
             f"PS1={df2['PS1'].sum()} ({100*df2['PS1'].sum()/n:.1f}%)  "
             f"PM5={df2['PM5'].sum()} ({100*df2['PM5'].sum()/n:.1f}%)  "
             f"PM5_Strong={df2['PM5_Strong'].sum()} ({100*df2['PM5_Strong'].sum()/n:.1f}%)")
    return out


# ═══════════════════════════════════════════════════════════════════════
# Step 1.5 — HHL PLM 信号 join
# ═══════════════════════════════════════════════════════════════════════

PLM_COLS = [
    "plm_pred_pb", "plm_mech_LOF", "plm_mech_DN",
    "plm_mech_trafficking", "plm_mech_transport_LOF", "plm_dbgain_pred",
]


def step_hhl(split: str) -> Path:
    """Step 1.5: 加 6 列 PLM 信号。"""
    src = PATHS["cache"] / f"enriched_{split}_dom_ps1.parquet"
    out = PATHS["cache"] / f"enriched_{split}_with_hhl.parquet"
    require_input(src, f"先跑 step ps1_pm5 --split {split}")

    hhl_csv_name = CFG["hhl_source"].get(split)
    if not hhl_csv_name:
        log.warning(f"  [{split}] config.yaml hhl_source 没配置,跳过")
        return None
    hhl_csv = PATHS["hhl_preds"] / hhl_csv_name
    require_input(hhl_csv, f"HHL PLM 预测 CSV 不存在: {hhl_csv}")

    df = pd.read_parquet(src)
    hhl = pd.read_csv(hhl_csv)
    missing = [c for c in PLM_COLS if c not in hhl.columns]
    if missing:
        raise RuntimeError(f"HHL CSV {hhl_csv.name} 缺少列: {missing}")

    keep = ["gene", "protein_change"] + PLM_COLS
    hhl_slim = hhl[keep].drop_duplicates(subset=["gene", "protein_change"])

    before = len(df)
    out_df = df.merge(hhl_slim, on=["gene", "protein_change"], how="left")
    if len(out_df) != before:
        raise RuntimeError(
            f"merge 后行数变了 {before} → {len(out_df)} "
            f"(HHL CSV 可能有重复 (gene, protein_change))"
        )

    matched = out_df["plm_pred_pb"].notna().sum()
    out_df.to_parquet(out, index=False)
    log.info(f"  [{split}] ✓ 写出 {out.name}  "
             f"PLM 命中 {matched}/{before} ({100*matched/before:.1f}%)")
    return out


# ═══════════════════════════════════════════════════════════════════════
# Step 1.6 — 干净预测器 (拉 myvariant.info,带 sqlite cache + 重试)
# ═══════════════════════════════════════════════════════════════════════

def _network_cache_init() -> sqlite3.Connection:
    """初始化 sqlite cache for myvariant 调用。"""
    p = PATHS["network_cache"]
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mv_cache (
            key TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            ts INTEGER NOT NULL
        )
    """)
    conn.commit()
    return conn


_mv_db_lock = threading.Lock()


def _mv_cache_get(conn, key: str) -> dict | None:
    with _mv_db_lock:
        row = conn.execute("SELECT payload FROM mv_cache WHERE key=?", (key,)).fetchone()
    if row:
        return json.loads(row[0])
    return None


def _mv_cache_put(conn, key: str, payload: dict) -> None:
    with _mv_db_lock:
        conn.execute(
            "INSERT OR REPLACE INTO mv_cache (key, payload, ts) VALUES (?, ?, ?)",
            (key, json.dumps(payload), int(time.time())),
        )
        conn.commit()


def _flatten_mv_record(rec: dict) -> dict:
    """从 myvariant.info 嵌套结构里抽干净预测器分数 + gnomAD hom count。"""
    db = rec.get("dbnsfp", {}) if rec else {}
    out = {}
    for key, prefix in [("eve", "mv_eve"), ("esm1b", "mv_esm1b"),
                        ("primateai", "mv_primateai")]:
        node = db.get(key, {}) or {}
        score = node.get("score")
        if isinstance(score, list):
            score = min(score) if score else None
        out[f"{prefix}_score"] = score
        out[f"{prefix}_rank"] = node.get("rankscore")
    # phyloP — current dbNSFP path is dbnsfp.phylop.100way_vertebrate.{score,rankscore}
    # (was incorrectly dbnsfp.phylop_100way_vertebrate.* before 2026-05-03 fix)
    phylop_root = db.get("phylop", {}) or {}
    pp = phylop_root.get("100way_vertebrate", {}) or {}
    out["mv_phylop_score"] = pp.get("score")
    out["mv_phylop_rank"] = pp.get("rankscore")
    # GERP — myvariant fields filter rejects '++' chars; we query the new
    # dbnsfp.gerp.91_mammals path. The old dbnsfp.gerp++.{rs,rs_rankscore}
    # exists in raw data but is not retrievable via fields filter.
    gerp_root = db.get("gerp", {}) or {}
    gm = gerp_root.get("91_mammals", {}) or {}
    out["mv_gerp_score"] = gm.get("score")
    out["mv_gerp_rank"] = gm.get("rankscore")
    # REVEL / CADD / AlphaMissense — full-coverage paths via dbNSFP for
    # variants without ClinVar ids (e.g. MAVE-only). REVEL score is a list
    # (one per transcript); take max (worst case for pathogenicity).
    revel_node = db.get("revel", {}) or {}
    rv_score = revel_node.get("score")
    if isinstance(rv_score, list):
        rv_score = max(rv_score) if rv_score else None
    out["mv_revel_score_full"] = rv_score
    out["mv_revel_rank_full"] = revel_node.get("rankscore")
    am_node = db.get("alphamissense", {}) or {}
    am_score = am_node.get("score")
    if isinstance(am_score, list):
        am_score = max(am_score) if am_score else None
    am_pred = am_node.get("pred")
    if isinstance(am_pred, list):
        am_pred = am_pred[0] if am_pred else None
    out["mv_am_score_full"] = am_score
    out["mv_am_rank_full"] = am_node.get("rankscore")
    out["mv_am_pred_full"] = am_pred
    cadd_node = (rec or {}).get("cadd", {}) or {}
    out["mv_cadd_phred_full"] = cadd_node.get("phred")
    out["mv_cadd_raw_full"] = cadd_node.get("rawscore")
    # gnomAD homozygous counts — for BS2 (healthy adult hom evidence).
    # gnomad_exome / gnomad_genome are top-level keys in myvariant response,
    # not nested under dbnsfp.
    def _hom(node) -> int | None:
        if node is None:
            return None
        # myvariant returns either a scalar int or a dict {hom_total, ...}
        if isinstance(node, int):
            return node
        if isinstance(node, dict):
            v = node.get("hom_total") or node.get("hom") or node.get("nhomalt")
            return int(v) if v is not None else None
        return None
    ge = (rec or {}).get("gnomad_exome", {}) or {}
    gg = (rec or {}).get("gnomad_genome", {}) or {}
    hom_e = _hom(ge.get("hom"))
    hom_g = _hom(gg.get("hom"))
    # Total = sum of available cohorts (None treated as 0 only in sum).
    if hom_e is None and hom_g is None:
        out["mv_gnomad_hom_total"] = None
    else:
        out["mv_gnomad_hom_total"] = (hom_e or 0) + (hom_g or 0)
    out["mv_gnomad_hom_exome"] = hom_e
    out["mv_gnomad_hom_genome"] = hom_g
    return out


def _mv_query_with_retry(query: str, conn) -> dict | None:
    """带 sqlite cache + 重试的 myvariant 查询。"""
    cached = _mv_cache_get(conn, query)
    if cached is not None:
        return cached or None  # 空 dict 表示之前查过但无结果

    cfg = CFG["myvariant"]
    fields = ",".join(cfg["fields"])
    last_err = None
    for attempt in range(cfg["max_retries"]):
        try:
            r = requests.get(
                cfg["query_url"],
                params={"q": query, "fields": fields, "size": 1},
                timeout=cfg["timeout_sec"],
            )
            r.raise_for_status()
            hits = r.json().get("hits", [])
            payload = _flatten_mv_record(hits[0]) if hits else {}
            _mv_cache_put(conn, query, payload)
            time.sleep(cfg["rate_limit_sec"])
            return payload or None
        except Exception as e:
            last_err = e
            sleep_s = cfg["retry_backoff"] ** attempt
            log.debug(f"  myvariant retry {attempt+1}/{cfg['max_retries']}: {e} (sleep {sleep_s:.1f}s)")
            time.sleep(sleep_s)
    log.warning(f"  myvariant 查询失败 (放弃): {query[:80]} ... → {last_err}")
    return None


CLEAN_PREDICTOR_COLS = [
    "mv_eve_score", "mv_eve_rank",
    "mv_esm1b_score", "mv_esm1b_rank",
    "mv_primateai_score", "mv_primateai_rank",
    "mv_phylop_score", "mv_phylop_rank",
    "mv_gerp_score", "mv_gerp_rank",
    # gnomAD homozygous counts — for BS2 rule
    "mv_gnomad_hom_total", "mv_gnomad_hom_exome", "mv_gnomad_hom_genome",
    # REVEL / AlphaMissense / CADD via dbNSFP (full-coverage; not gated by
    # ClinVar id). Used for MAVE benchmarking + cross-validation against the
    # ClinVar-id-only final_* columns from step 1.1.
    "mv_revel_score_full", "mv_revel_rank_full",
    "mv_am_score_full", "mv_am_rank_full", "mv_am_pred_full",
    "mv_cadd_phred_full", "mv_cadd_raw_full",
]


_thread_local = threading.local()


def _get_thread_conn() -> sqlite3.Connection:
    """Per-thread sqlite connection so ThreadPoolExecutor workers can each
    own their own handle (sqlite3 conns are not safe across threads)."""
    if not hasattr(_thread_local, "conn"):
        _thread_local.conn = sqlite3.connect(str(PATHS["network_cache"]),
                                              timeout=30.0)
        _thread_local.conn.execute("PRAGMA journal_mode=WAL")
    return _thread_local.conn


def _mv_worker(args):
    """ThreadPoolExecutor worker: (idx, query) → (idx, scores_or_None)."""
    idx, query = args
    return idx, _mv_query_with_retry(query, _get_thread_conn())


def step_clean_predictors(split: str, n_workers: int = 4) -> Path:
    """Step 1.6: 加 EVE / ESM1b / PrimateAI / phyloP / GERP / REVEL / CADD /
    AlphaMissense 列。Multi-threaded (default 8 workers); sqlite cache uses
    per-thread connections + WAL mode."""
    # val_temporal_extended 用 temporal_clean 版本作输入
    if split == CFG["temporal"]["source_split"]:
        src = PATHS["cache"] / f"enriched_{split}_temporal_clean.parquet"
        out = PATHS["cache"] / f"enriched_{split}_temporal_clean_with_clean_predictors.parquet"
    else:
        src = PATHS["cache"] / f"enriched_{split}_dom_ps1.parquet"
        out = PATHS["cache"] / f"enriched_{split}_with_clean_predictors.parquet"

    require_input(src, f"先跑 step temporal 或 ps1_pm5 --split {split}")

    df = pd.read_parquet(src).copy()
    for col in CLEAN_PREDICTOR_COLS:
        df[col] = pd.NA

    # Make sure cache table exists (main-thread init); workers reuse the file.
    init_conn = _network_cache_init()
    init_conn.close()

    has_vid = "variation_id" in df.columns
    n_total = len(df)

    # Build list of (Index, query) work items
    work: list[tuple[int, str]] = []
    if has_vid and df.variation_id.notna().any():
        log.info(f"  [{split}] 用 variation_id 查询 "
                 f"({df.variation_id.notna().sum()} 个,{n_workers} workers)")
        for row in df.itertuples():
            if pd.isna(row.variation_id):
                continue
            vid = int(row.variation_id)
            work.append((row.Index, f"clinvar.variant_id:{vid}"))
    else:
        log.info(f"  [{split}] 用 (gene, aa_pos, ref, alt) 查询 "
                 f"({n_total} 个,{n_workers} workers)")
        import re
        aa_re = re.compile(r"^([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)$")
        for row in df.itertuples():
            m = aa_re.match(str(row.protein_change))
            if not m:
                continue
            ref_3, pos, alt_3 = m.group(1), m.group(2), m.group(3)
            ref_1 = AA_3TO1.get(ref_3)
            alt_1 = AA_3TO1.get(alt_3) or alt_3
            if not ref_1:
                continue
            q = (f"dbnsfp.genename:{row.gene}* AND dbnsfp.aa.pos:{pos} "
                 f"AND dbnsfp.aa.ref:{ref_1} AND dbnsfp.aa.alt:{alt_1}")
            work.append((row.Index, q))

    n_done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_mv_worker, w) for w in work]
        for i, fut in enumerate(as_completed(futs), 1):
            idx, scores = fut.result()
            if scores:
                for col in CLEAN_PREDICTOR_COLS:
                    if scores.get(col) is not None:
                        df.at[idx, col] = scores[col]
                n_done += 1
            if i % 200 == 0:
                log.info(f"    进度: {i}/{len(work)}  命中 {n_done}")

    # cast to numeric
    for col in CLEAN_PREDICTOR_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.to_parquet(out, index=False)
    log.info(f"  [{split}] ✓ 写出 {out.name}  命中 {n_done}/{n_total}")
    log.info(f"      EVE {df['mv_eve_score'].notna().sum()} | "
             f"ESM1b {df['mv_esm1b_score'].notna().sum()} | "
             f"PrimateAI {df['mv_primateai_score'].notna().sum()}")
    return out


# ═══════════════════════════════════════════════════════════════════════
# Step 1.7 — 合并 1.5 + 1.6 输出 → 单 CSV(用户层面唯一可见的输出)
# ═══════════════════════════════════════════════════════════════════════

# 干净预测器 + gnomAD hom count 列(从 1.6 输出取过来 join 进 1.5)
_CONSOLIDATE_FROM_CLEAN = [
    "mv_eve_score", "mv_eve_rank",
    "mv_esm1b_score", "mv_esm1b_rank",
    "mv_primateai_score", "mv_primateai_rank",
    "mv_phylop_score", "mv_phylop_rank",
    "mv_gerp_score", "mv_gerp_rank",
    "mv_gnomad_hom_total", "mv_gnomad_hom_exome", "mv_gnomad_hom_genome",
]


def step_consolidate_csv(split: str) -> Path | None:
    """Step 1.7: 合并 1.5 (with_hhl) + 1.6 (with_clean_predictors) → 单 CSV。

    输出路径:step1_enrich/outputs/enriched_<split>.csv
    包含变体所有富化字段(规则引擎需要的全部列)。

    val_temporal_extended 用 temporal_clean 版的 1.6 输出
    (PS1/PM5 ref 限于 < 2024-01-01 的 ClinVar)。
    """
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1.5 输入(每个 split 都有)
    hhl_path = PATHS["cache"] / f"enriched_{split}_with_hhl.parquet"
    # 1.6 输入(val_temporal 用 temporal_clean 版)
    if split == CFG["temporal"]["source_split"]:
        clean_path = PATHS["cache"] / f"enriched_{split}_temporal_clean_with_clean_predictors.parquet"
    else:
        clean_path = PATHS["cache"] / f"enriched_{split}_with_clean_predictors.parquet"

    if not clean_path.exists():
        log.warning(f"  [{split}] 跳过 consolidate — 缺 {clean_path.name}(先跑 step clean_predictors)")
        return None

    # If HHL preds aren't configured for this split (e.g. val_mave_*), use
    # the post-1.3 parquet as base and fill PLM columns with NaN. This lets
    # us run step2/step3 on rule-only signals without depending on the PLM.
    if hhl_path.exists():
        hhl = pd.read_parquet(hhl_path)
    else:
        log.info(f"  [{split}] no HHL preds; using post-PS1 parquet as base "
                 f"(PLM columns will be NaN)")
        base = PATHS["cache"] / f"enriched_{split}_dom_ps1.parquet"
        require_input(base, f"先跑 step ps1_pm5 --split {split}")
        hhl = pd.read_parquet(base)
        for col in PLM_COLS:
            hhl[col] = pd.NA

    clean = pd.read_parquet(clean_path)
    keep = ["gene", "protein_change"] + [c for c in _CONSOLIDATE_FROM_CLEAN if c in clean.columns]
    clean_subset = clean[keep].drop_duplicates(["gene", "protein_change"])
    merged = hhl.merge(clean_subset, on=["gene", "protein_change"], how="left")
    if len(merged) != len(hhl):
        raise RuntimeError(
            f"consolidate row drift: {len(merged)} vs {len(hhl)} "
            f"({split}) — clean_predictors 有重复 (gene, protein_change)?"
        )

    out = out_dir / f"enriched_{split}.csv"
    merged.to_csv(out, index=False)

    # log 一些覆盖率数字
    n = len(merged)
    cov_lines = []
    for col in ["mv_eve_score", "mv_esm1b_score", "mv_primateai_score",
                "mv_gnomad_hom_total"]:
        if col in merged.columns:
            cov_lines.append(f"{col.replace('mv_','')}={int(merged[col].notna().sum())}/{n}")
    log.info(
        f"  [{split}] ✓ 写出 {out.relative_to(out_dir.parent.parent)} "
        f"({n} rows × {len(merged.columns)} cols)\n"
        f"      coverage: {', '.join(cov_lines)}"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════
# 主控
# ═══════════════════════════════════════════════════════════════════════

STEPS = {
    "enrich":            step_enrich,
    "domains":           step_domains,
    "ps1_pm5":           step_ps1_pm5,
    "temporal":          step_temporal,
    "hhl":               step_hhl,
    "clean_predictors":  step_clean_predictors,
    "consolidate_csv":   step_consolidate_csv,
}

STEP_ORDER = ["enrich", "domains", "ps1_pm5", "temporal", "hhl",
              "clean_predictors", "consolidate_csv"]


def cmd_check() -> None:
    """--check: 只验证输入,不跑。"""
    banner(log, "DRY-RUN: 验证输入文件")
    issues = []

    # 共享输入
    shared = [
        ("DVD CSV", PATHS["hearing_data"] / "external/dvd_all_curated.csv"),
        ("myvariant CSV", PATHS["hearing_data"] / "external/baselines/myvariant_scores.csv"),
        ("gnomAD constraint", PATHS["hearing_data"] / "external/gnomad_v4_constraint.tsv"),
        ("ClinVar HHL", PATHS["hearing_data"] / "clinvar_hhl_all.csv"),
    ]
    for name, p in shared:
        ok = p.exists()
        log.info(f"  {'✓' if ok else '✗'} {name}: {p}")
        if not ok: issues.append((name, str(p)))

    # UniProt 目录
    up = PATHS["hearing_data"] / "external/uniprot"
    n_json = len(list(up.glob("*.json"))) if up.exists() else 0
    log.info(f"  {'✓' if n_json > 0 else '✗'} UniProt JSONs: {n_json} 个 in {up}")
    if n_json == 0: issues.append(("UniProt JSONs", str(up)))

    # 每个 split 的 CSV 和 HHL preds
    for split in SPLITS:
        sp = PATHS["hearing_data"] / f"splits/{split}.csv"
        hhl_name = CFG["hhl_source"].get(split)
        hh = (PATHS["hhl_preds"] / hhl_name) if hhl_name else None
        log.info(f"  [{split}]")
        log.info(f"    {'✓' if sp.exists() else '✗'} split CSV: {sp}")
        if hh:
            log.info(f"    {'✓' if hh.exists() else '✗'} HHL CSV: {hh}")
            if not hh.exists(): issues.append((f"HHL CSV [{split}]", str(hh)))
        if not sp.exists(): issues.append((f"split CSV [{split}]", str(sp)))

    if issues:
        log.error(f"❌ 发现 {len(issues)} 个缺失的输入:")
        for name, p in issues:
            log.error(f"   - {name}: {p}")
        sys.exit(1)
    log.info("✅ 所有输入文件齐全,可以跑 --all 或 --step <name>")


def cmd_run(step: str | None, split: str | None, skip: list[str]) -> None:
    """跑 step (None=全部)。"""
    splits_to_run = [split] if split else SPLITS
    skip = skip or []

    if step:
        if step not in STEPS:
            log.error(f"未知 step '{step}',可选: {list(STEPS.keys())}")
            sys.exit(1)
        for s in splits_to_run:
            banner(log, f"Step: {step}  [split={s}]")
            STEPS[step](s)
        return

    # --all: 按顺序跑所有 step
    for step_name in STEP_ORDER:
        if step_name in skip:
            log.info(f"⏭  跳过 step: {step_name}")
            continue
        for s in splits_to_run:
            banner(log, f"Step: {step_name}  [split={s}]")
            try:
                STEPS[step_name](s)
            except FileNotFoundError as e:
                log.error(f"  [{s}] 输入缺失: {e}")
                continue


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: 数据富化 pipeline")
    parser.add_argument("--check", action="store_true",
                        help="dry-run,只验证输入文件存在")
    parser.add_argument("--all", action="store_true",
                        help="跑所有 step (按 STEP_ORDER 顺序)")
    parser.add_argument("--step", type=str, default=None,
                        help=f"跑某个 step (可选: {list(STEPS.keys())})")
    parser.add_argument("--split", type=str, default=None,
                        help=f"只跑某个 split (可选: {SPLITS})")
    parser.add_argument("--skip", type=str, nargs="*", default=[],
                        help="--all 时跳过哪几个 step (e.g. clean_predictors)")
    args = parser.parse_args()

    if args.check:
        cmd_check()
        return
    if args.all or args.step:
        cmd_run(args.step, args.split, args.skip)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
