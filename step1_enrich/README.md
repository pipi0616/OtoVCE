# Step 1 — 数据富化(`step1_enrich/`)

把所有变体表合并干净,加上规则引擎需要的全部字段,产出 6 份 parquet 给 Step 2 用。

---

## 目录结构

```
step1_enrich/
├── README.md       ← 这份文件
├── run.py          ← 入口
├── pipeline.py     ← 6 个子步骤实现(主体代码)
├── utils.py        ← 共享小工具
├── config.yaml     ← 路径 + split 列表 + myvariant API 参数
├── inputs/         ← 输入(symlinks 指向 hearing/ 项目,真实文件不在本仓)
│   ├── hearing_data/   → /...../hearing/data
│   └── hhl_preds/      → /...../hearing/phase4v3_results/preds
└── outputs/        ← (待重构,见下面"输出重构计划")
```

---

## 跑法

从项目根 `hearing_agent/` 目录:

```bash
python step1_enrich/run.py --check                          # 只验证输入文件存在
python step1_enrich/run.py --all                            # 全部跑(~30 min,clean_predictors 这步最慢)
python step1_enrich/run.py --all --skip clean_predictors    # 跳过最慢那步
python step1_enrich/run.py --step domains                   # 只跑某一步
python step1_enrich/run.py --step ps1_pm5 --split val_temporal_extended
```

---

## 输入(7 份外部文件,通过 `inputs/` 下的 symlinks 访问)

真实文件在 `hearing/` 项目里。本项目通过 2 个 symlink 暴露:
- `step1_enrich/inputs/hearing_data` → `hearing/data`
- `step1_enrich/inputs/hhl_preds` → `hearing/phase4v3_results/preds`

换机器只需改这 2 个 symlink,`config.yaml` 不动。

| # | 文件 | 用途 | 关键列 |
|---|---|---|---|
| 1 | `hearing/data/external/dvd_all_curated.csv` | DVD 248K 听力变体目录 | `gene, hgvs_p, protein_pos, revel, cadd_phred, overall_max_maf, consequence, pmid` |
| 2 | `hearing/data/external/baselines/myvariant_scores.csv` | myvariant 缓存(AlphaMissense + 备用) | `clinvar_id, gnomad_af, revel, am_score, am_pred, cadd_phred` |
| 3 | `hearing/data/external/gnomad_v4_constraint.tsv` | gnomAD v4 gene 级 constraint | `gene, mane_select, mis.z_score, mis.oe, lof.pLI, lof.oe` |
| 4 | `hearing/data/external/uniprot/*.json` (×164) | UniProt 蛋白功能域 | `features[].type, location.start/end, description` |
| 5 | `hearing/data/clinvar_hhl_all.csv` | ClinVar HHL 子集 → PS1/PM5 reference | `gene, protein_change, aa_pos, ClinicalSignificance, LastEvaluated, VariationID` |
| 6 | `hearing/data/splits/<split>.csv` (×5) | 5 个 split 的变体列表(要打分的变体) | `gene, aa_pos, protein_change, variation_id, y` |
| 7 | `hearing/phase4v3_results/preds/*.csv` (×5) | HHL PLM 6 列预测信号 | `gene, protein_change, plm_pred_pb, plm_mech_LOF, plm_mech_DN, plm_mech_trafficking, plm_mech_transport_LOF, plm_dbgain_pred` |

> **5 个 split**: `train`, `val_dvd_strong`, `val_holdgene_otof`, `val_temporal_extended`, `vus_pool`(本论文最终只用后 3 个验证集)。

---

## ⭐ 输出 — 用户层面唯一可见

**`step1_enrich/outputs/enriched_<split>.csv`** —— 一份 CSV per split,**58 列**,Excel 可开。

CSV 包含规则引擎需要的全部字段:DVD 富化 + domain + PS1/PM5 + HHL PLM 6 列 + 干净预测器(EVE/ESM1b/PrimateAI/phyloP/GERP) + gnomAD homozygous count。

下游(Step 3 规则引擎)直接读这份 CSV。

## 内部中间产物(不用 care,debug 时才看)

每个子步骤跑完会写一份 parquet 到 `data/cache/`,作为 resume 缓存:

| 子步骤 | 实现 | 中间 parquet | 增加的列 |
|---|---|---|---|
| 1.1 `enrich` | `step_enrich()` | `enriched_<split>.parquet` | DVD MAF/REVEL/CADD + AM + gene constraint + consequence |
| 1.2 `domains` | `step_domains()` | `enriched_<split>_dom.parquet` | `in_domain, domain_name, domain_type` |
| 1.3 `ps1_pm5` | `step_ps1_pm5()` | `enriched_<split>_dom_ps1.parquet` | `PS1, PM5, PM5_Strong` |
| 1.4 `temporal` | `step_temporal()` | `enriched_val_temporal_extended_temporal_clean.parquet` | 用 `< 2024-01-01` ClinVar 重算 PS1/PM5(防 future leak;**只对 val_temporal_extended 跑**) |
| 1.5 `hhl` | `step_hhl()` | `enriched_<split>_with_hhl.parquet` | 6 列 PLM 信号 |
| 1.6 `clean_predictors` | `step_clean_predictors()` | `enriched_<split>_with_clean_predictors.parquet` | 10 列干净预测器 + 3 列 gnomAD hom count |
| **1.7** | **`step_consolidate_csv()`** | **`step1_enrich/outputs/enriched_<split>.csv`** ⭐ | 合并 1.5 + 1.6 → 用户层面输出 |

跑 `--all` 自动按 1.1→1.2→...→1.7 顺序跑完。
跑 `--step consolidate_csv` 只重生 CSV(不重跑富化)。

---

## 子步骤之间的依赖

```
1.1 enrich
   ↓
1.2 domains
   ↓
1.3 ps1_pm5
   ├─→ 1.4 temporal *(只 val_temporal)
   │      ↓
   │   1.6 clean_predictors (用 temporal_clean 版作输入)
   │      └─┐
   ├─→ 1.5 hhl (PLM 6 列)
   │      └─┐
   │        ↓
   └─────→  1.7 consolidate_csv → step1_enrich/outputs/enriched_<split>.csv ⭐

* val_temporal_extended 的 1.6 输入用 temporal_clean 版本(防 future leak)
⭐ 用户层面唯一输出,Step 3 / 下游 analysis 都读这个
```

---

## 改东西怎么改?

| 想做什么 | 改哪 |
|---|---|
| 换电脑(改路径) | `config.yaml` → `paths` |
| 加新 split | `config.yaml` → `splits` 列表 + `hhl_source` 映射 |
| 改 temporal cutoff | `config.yaml` → `temporal.cutoff_date` |
| 改 myvariant API 参数(限速 / 字段) | `config.yaml` → `myvariant` |
| 加新预测器到 1.6 | `config.yaml` → `myvariant.fields` + `pipeline.py` 的 `_flatten_mv_record()` 和 `CLEAN_PREDICTOR_COLS` + `_CONSOLIDATE_FROM_CLEAN` |
| 加新 ACMG 规则 | `src/rules/<category>_rules.py` 写 `apply_<RULE>(v)` + `hl_vcep_engine.py` 的 `run_rules()` 钩入 |

---

## 历史

旧版叫 `src/io/`,已经归档在 `_archive/src_io_replaced_by_step1_enrich_2026-05-02/`。这一版是它的 vectorized 重写(快 ~100×,加了 sqlite cache + 重试 + 配置化)。
