# Step 2 — 跑 ACMG 规则,输出可读 CSV(`step2_rules/`)

对每个变体应用 17 条确定性 ACMG 规则(**不调 LLM**),把每条规则有没有 fire / 用什么 strength / 为什么 fire,写成一份 Excel 可直接打开的 CSV。

## 这一步的设计目的

让 ACMG 推理**完全可见**,不再是黑箱:
- Excel 打开 CSV → 一行变体看完所有规则细节
- 临床医生 / 审稿人 / 你自己 debug 都能直接读懂
- 跟 Step 3(LLM 评分)解耦 — 这一步纯确定性,可重复

## 目录结构

```
step2_rules/
├── README.md           ← 这份文件
├── rules.py            ← 主体代码
├── __init__.py
├── inputs/
│   └── from_step1/     → ../../step1_enrich/outputs/  (symlink)
└── outputs/
    └── rules_fired_<split>.csv
```

## 跑法

```bash
# 全部 split
python step2_rules/rules.py

# 单个 split
python step2_rules/rules.py val_holdgene_otof

# 多个 split
python step2_rules/rules.py val_holdgene_otof val_temporal_extended
```

## 输出 CSV 长什么样

每行一个变体,列顺序:

```
gene | protein_change | aa_pos | y | consequence | inheritance |
PVS1_fired | PVS1_strength | PVS1_evidence |
PS1_fired  | PS1_strength  | PS1_evidence  |
... (17 条规则各 3 列)
net_pts | preliminary_class
```

总列数:6 + 17×3 + 2 = **59 列**。

打开后,**任何变体看一眼就知道**:
- 哪几条规则 fire 了
- 每条 strength 是 supporting / moderate / strong / very_strong
- 每条 evidence 字段是文字说明(eg. "gnomAD AF 0.001 < 0.005 (AR threshold)")
- 总分(Tavtigian net points)和初步分类

## 17 条规则覆盖

按 ACMG 大类:

| 类别 | 规则 |
|---|---|
| 致病 — Very Strong | PVS1 |
| 致病 — Strong | PS1 |
| 致病 — Moderate | PM1, PM4, PM5 |
| 致病 — Supporting | PM2_Supporting, PP2, PP3 |
| 良性 — Stand-alone | BA1 |
| 良性 — Strong | BS1, BS2 |
| 良性 — Supporting | BP1, BP4, BP7 |
| **HL 特化扩展(非标准 ACMG)** | PP4_HL_mech, PP_PLM_supporting, BP4_HL_mech |

✻ 注意:**PS3, BS3, PS4 三条 LLM 驱动的规则不在这里**,它们在 Step 3(LLM 阶段)处理。

## 跟旧版 Step 2 的区别

| | 旧 02_merge.py | 现 step2_rules/rules.py |
|---|---|---|
| 输入 | 2 份 parquet | 1 份 CSV(step1 output) |
| 工作 | 合并两份 parquet | **跑规则 + 输出可读理由** |
| 输出 | parquet(二进制) | CSV(可读) |
| 信息量 | 0(纯搬运) | 高(每条规则的逐行决策可见) |

## 依赖

跑 step 2 之前必须先跑 step 1:
```bash
python step1_enrich/run.py --all --split <split>
python step2_rules/rules.py <split>
```
