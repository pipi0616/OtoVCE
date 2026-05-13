# InterVar 对比(`analysis/intervar/`)

跟 InterVar(Li & Wang 2017,wInterVar API)做 head-to-head 对比,服务 **Story A pilot** 和 **故事 E 失败模式分析**(见 [docs/story_plan.md](../../docs/story_plan.md))。

---

## 目录里就 4 个东西

```
analysis/intervar/
├── README.md      ← 这份文件
├── fetch.py       ← 拉 InterVar API 数据(已跑过,数据在 data/cache/)
├── compare.py     ← 对比 v3 模型 vs InterVar,出 metrics
├── outputs/       ← 跑出来的报告 + table
└── reference/     ← 历史参考(只读,数字过期)
    ├── old_S5_2026-04-29.md         ← 旧 supplementary §S5
    ├── old_S8_full_tool_comparison.md
    ├── old_fig_main.py              ← 旧 figure 脚本(对应过期模型)
    └── old_fig_alt.py
```

---

## 跑法

从项目根 `hearing_agent/` 跑:

```bash
# Step 1 (一次性,数据已存在,通常不用重跑):
python analysis/intervar/fetch.py
# → data/cache/intervar_baseline_val_temporal_extended.parquet

# Step 2 (随时可重跑,1 秒就出结果):
python analysis/intervar/compare.py
# → analysis/intervar/outputs/pilot_story_a_<today>.md
# → analysis/intervar/outputs/pilot_story_a_<today>_metrics.csv
```

---

## 输入 / 输出(compare.py)

### 输入(都在 `data/cache/`)

| 文件 | 来源 | 用途 |
|---|---|---|
| `intervar_baseline_val_temporal_extended.parquet` | fetch.py 跑过的 | InterVar 1885 变体的分类 + 28 条 ACMG 规则 firing |
| `agent_run_val_temporal_extended_1885_llm_lit_v2_v3_pp3_active.parquet` | Step 4 (`scripts/04_aggregate.py`) 出的 | v3 当前模型的 3 层分类 (`cls_baseline_no_pp3`, `cls_with_pp3_no_llm`, `cls_with_pp3_with_llm`) |
| `enriched_val_temporal_extended_temporal_clean.parquet` | step1_enrich 出的 | 提供 ground truth `y` 列(1=P/LP, 0=B/LB) |

### 输出

| 文件 | 内容 |
|---|---|
| `outputs/pilot_story_a_<today>.md` | Markdown 报告:5 个分类列的 Sens/FPR/FN/VUS rate 对比表 + 4 象限混淆矩阵 + PP5/BP6 firing 审计 + Story A go/no-go 判定 |
| `outputs/pilot_story_a_<today>_metrics.csv` | 同上但是 CSV 格式,方便后续做 figure |

---

## 5 个被对比的"方法"

`compare.py` 会一次算 5 个分类列的指标:

| # | 方法 | 列名 | 说明 |
|---|---|---|---|
| 1 | InterVar 默认 | `intervar_class` | 上游 wInterVar 直接出的(用 PP5/BP6) |
| 2 | InterVar 去 PP5/BP6 | `intervar_no_pp5bp6` | compare.py 里现算 — fair 对比版(去掉 ClinVar-as-evidence 的循环) |
| 3 | v3 baseline(规则,PP3 关) | `cls_baseline_no_pp3` | 当前生产 baseline,PP3/BP4 不 fire |
| 4 | v3 + PP3/BP4(无 LLM) | `cls_with_pp3_no_llm` | 规则 + 干净预测器,但没 LLM |
| 5 | v3 完整 | `cls_with_pp3_with_llm` | 当前 v3 完整管线 |

**关键对比**:
- (1) vs (5):default-default,**这是 paper 第一眼看的数字**
- (2) vs (5):**fair 对比** — 都不用 ClinVar-as-evidence,这个数字最 defensible
- (3) vs (4) vs (5):你模型自己的 ablation(PP3/BP4 + LLM 各贡献多少)

---

## InterVar 去 PP5/BP6 的简化策略(compare.py 里实现)

理论上去 PP5/BP6 要重新跑 InterVar 的 Tavtigian 点数引擎。我们用旧 S5 文档里的 conservative heuristic:

- 如果 InterVar 给 P/LP **且** PP5 fire **且**没有 PVS1/PS1/PS3/PS4 任何一个 co-fire → 去 PP5 后这个 call 翻成 VUS
- 如果 InterVar 给 B/LB **且** BP6 fire **且**没有 BA1/BS1/BS2/BS3/BS4 任何一个 co-fire → 去 BP6 后翻成 VUS
- 其他 case 不动

这是**保守版**(只翻完全依赖被去掉规则的 call)。真完整的"去 PP5/BP6 重跑"需要重写 InterVar 的 point engine,对一个 pilot 是 overkill。**注意**:用这个数字写 paper 时,要明确说明 strip 策略(保守 vs 完整)。

---

## Story A go/no-go 判定标准

跑完 `compare.py` 看输出报告。Story A(VUS 解决率)能当 paper 主线的硬条件:

| 条件 | 阈值 |
|---|---|
| VUS 减少 vs InterVar default | ≥ 15 percentage points |
| Sens 不掉 | v3 Sens ≥ InterVar default Sens |
| FPR 不涨 | v3 FPR ≤ InterVar default FPR + 1pp |

3 个都过 → Story A 主线 commit
任何一个不过 → 重新评估 narrative(看 [docs/story_plan.md](../../docs/story_plan.md) 的故事 F:Fair Benchmarking)

---

## 历史

- **2026-04-29** — 第一版对比(旧模型,v2),数字写在 `reference/old_S5_2026-04-29.md`,但对应的模型输出已搬到 `data/cache/archive/`
- **2026-05-03** — 重写 compare.py,对当前 v3 模型重新跑(本 README 创建)
