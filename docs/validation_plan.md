# 验证集扩充计划

> 目标:把 paper 里"我们在哪些数据上验证、证明了什么"这一块讲到无懈可击。
> 现状:3 个验证集都是 DVD/ClinVar 衍生的同源数据,审稿人会问"过拟合 ClinVar 吗"。

---

## 当前验证集(已有)

| split | N | 性质 | 论文里的角色 |
|---|---|---|---|
| `val_temporal_extended` | 1885 | < 2024 训练 → 之后预测 | **Main result** |
| `val_holdgene_otof` | 205 | 训练时不见 OTOF 基因 | 基因外推 |
| `val_dvd_strong` | 1000 | DVD 强证据 | 干净标签上限 |

---

## 待补充的验证(逐项确认中)

### ✅ 1. ClinVar 时间增量 (val_clinvar_post2024) — **已确认要做**

**做什么**
拉 ClinVar 2024-01-01 之后**新提交**或 **LastEvaluated 被更新**的 167 个 HL 基因变体,作为独立 prospective 测试集。

**预期产出**
- `val_clinvar_post2024.csv` (~500-1500 个变体)
- 一份 sens/FP/FN 数字 → paper Table X 加一行
- VUS reclassification 命中率(2023 年的 VUS 在 2024+ 被重分类成 P/LP 的,模型当年判对率)

**能证明什么**
- 真正的 prospective 性能,比 `val_temporal_extended` 还硬
- "AI 比临床社区提前 X 年看出来" 的故事
- VUS 重分类的真实命中率

**🚨 数据泄露检查 — 硬性前置条件,不通过不报数字**
1. **LLM 文献 cutoff** — 修改 `agent/literature_retriever.py` 的 PubMed 调用,对这个 split 强制 `maxdate=2023/12/31`,不让 LLM 看到 2024+ 的论文摘要(否则 LLM 等于"事后诸葛亮")。
   - 验证方式:抽样 50 个 LLM 推理 trace,grep 引用的 PMID,确认全部 ≤ 2023 年发表
2. **ClinVar reference cutoff** — PS1/PM5 的 reference set(`clinvar_hhl_all.csv`)必须用 < 2024-01-01 版本。当前 `step_temporal()` 已经做了这件事,但要确认 cutoff 真的吃在 `val_clinvar_post2024` 这个 split 上。
3. **HHL PLM 训练 cutoff** — `phase4v3_delta_mt` 模型的训练标签必须不含 2024+ 的 ClinVar。回去 hearing/ 项目确认训练时用的 ClinVar dump 日期 ≤ 2023-12-31。
4. **DVD 数据时间** — DVD 自己也在更新,确认 `dvd_all_curated.csv` 是 2023 年或更早的 snapshot;否则 DVD 里可能已经有 2024 后才被收录的 P/LP 标签污染了 enrichment 阶段。
5. **myvariant 缓存日期** — `myvariant_scores.csv` 的拉取日期。AlphaMissense 本身固定不变,但 gnomAD AF 会随版本变,影响 BA1/BS1 fire 与否。
6. **ClinVar VariationID 去重** — 新版 ClinVar 里出现的 VariationID,如果在 < 2024 的 dump 里也存在(只是 LastEvaluated 改了),要决定算"新"还是"重分类"。建议两组都报。

**实施步骤**
- [ ] **Step A** — 写 `step1_enrich/clinvar_snapshot_check.py`,把上面 6 条逐条跑一次,出一份 `data/leak_audit_clinvar_post2024.md` 报告。**这一步过了才进 Step B**。
- [ ] **Step B** — 拉 ClinVar 月度 dump,过滤 2024-01-01 + 167 HL 基因 → `data/raw/clinvar_post2024_<dump_date>.vcf.gz`
- [ ] **Step C** — 解析 + 过滤(去掉 conflicting / VUS-only,只留 P/LP/LB/B)→ `splits/val_clinvar_post2024.csv`
- [ ] **Step D** — 加进 `step1_enrich/config.yaml` 的 splits 列表,跑 enrich pipeline
- [ ] **Step E** — 跑 `scripts/03_run.sh`(注意要锁 `maxdate=2023/12/31`)和 `scripts/04_aggregate.py`
- [ ] **Step F** — 后置审计:抽 50 个 LLM trace,验证文献引用日期合规

**预估成本** 2 个工作日 + ~$3 LLM 调用费

**风险**
- 重分类有时是"P → VUS"(撤回),如何对待要先定。建议:**最新一版判读为准**,旧的丢弃。
- "新增"中很多是老变体换 submitter,真·新 SNV 比想象少。要看 SNV-level uniqueness。
- HL 基因列表必须严格对齐当前 167 个,否则数字不可比。

---

### ✅ 2. MAVE / DMS 数据(MaveDB)— **已确认要做**

**做什么**
从 MaveDB 拉 HL 基因(预估 3-5 个有数据:GJB2 / 可能的 MYO7A / OTOF / SLC26A4 / TMC1)的 saturation mutagenesis functional scores,作为**独立于 ClinVar 的 wet-lab functional 验证集**。

**预期产出**
- `data/external_mave/<gene>_mave.csv`(每基因一份,含变体 + 连续 functional score)
- 每基因报 2 套数字(见下面 A/B 分组)
- Paper 一张 figure(box plot:LLM 分类 × MAVE 分布)+ 一张相关性 scatter

**核心 validation 策略 — A/B 分组报**

把 MAVE 测过的变体按"是否有临床文献"分成两组,**两组都报**:

- **A 组:有临床文献的变体**(出名变体,如 GJB2 p.Met34Thr)
  - LLM retrieval 能拿到 case report / 家系研究
  - 测的是"LLM 会不会从文献正确提取 PS3 证据"
  - 这是 paper 的**主要 contribution**(LLM 替代人工读文献)
- **B 组:没临床文献的变体**(novel 位点,如 GJB2 p.Cys169Arg)
  - LLM retrieval 啥也搜不到
  - LLM 只能靠 gene mechanism / structural context / PLM 信号 reasoning
  - 测的是"LLM 离开 lookup 是否还有推理能力"
  - 这是 paper 的**bonus claim**(emergent reasoning)
  - 即使 ρ ≈ 0 也无所谓 — 老实承认 LLM 是 lookup tool 也是诚实结论

**为什么不用搞"反作弊"**
之前担心"LLM 偷看 MAVE 论文 → 循环验证",经过讨论确认这个担忧不成立:
- LLM retrieval 用 PubMed E-utilities,**只能拿到 abstract**,拿不到 supplementary table
- MAVE 论文 abstract 描述实验整体(eg. "we measured 4000 variants, 65% damaging"),**不会列单个 variant score**
- 所以 LLM 物理上无法通过 retrieval 抄到具体变体的 MAVE 分数
- LLM 训练时可能记住了部分 MAVE 数据 — 这种风险存在,但 B 组(无文献变体)上的表现就能直接测出来:如果 LLM 在 B 组上还有显著相关 → 可能是训练记忆;但因为是 novel 位点,记住的概率本身就低

**对比方法(连续 vs 离散对齐)**
你模型其实有 3 层连续/序数信号可以拿来对比:
1. **Tavtigian net_pts**(连续整数)— 主分析,Spearman 相关 + scatter plot
2. **LLM PS3 strength**(序数 0/1/2/4/8)— **核心 LLM 验证**,只在 LLM fire 了 PS3 的子集上算 ρ
3. **HHL plm_pred_pb**(0-1)— 作为 baseline 对比

**实施步骤**
- [ ] **Step A** — 跑 MaveDB API,列出 167 个 HL 基因里实际有数据的(预估 3-5 个),每个基因下载 raw scores
- [ ] **Step B** — 写 `step1_enrich/mave_loader.py`,统一格式(gene + protein_change + score + score_uncertainty)
- [ ] **Step C** — 对齐 protein_change 到 MANE-select 转录本(MAVE 用残基号,管线用 protein_change)
- [ ] **Step D** — 加进 `step1_enrich/config.yaml` 作新的 split:`val_mave_<gene>`,跑 enrich pipeline
- [ ] **Step E** — 跑 `scripts/03_run.sh`(注意 LLM PS3 retrieval 不动,**让它正常工作**)
- [ ] **Step F** — A/B 分组:对每个变体跑 PubMed 查询,统计"除了 MAVE 论文之外,有没有 abstract 提到这个具体变体" → 分 A 组(有)和 B 组(无)
- [ ] **Step G** — 报数字:Spearman ρ × 3 信号 × A/B 两组 = 6 个数字 + box plot

**预估成本** 1 周 + ~$5 LLM 调用费

**风险**
- HL 基因 MAVE 覆盖窄(可能只 3-5 个基因)→ 这是 supplementary 验证,不能当 main result
- MAVE assay 测的功能不一定等于临床致病性(eg. GJB2 hemichannel 测试 ≠ gap junction 形成)→ 期望 ρ 0.5-0.7 就够好,文献参考 AlphaMissense 中位 0.5,EVE 0.45
- protein_change 到 MAVE 残基号映射要严格对齐 MANE-select,否则全错位
- 不同 MAVE 实验的 score 单位/方向不一样,需要按每篇论文给的阈值或 inflection point 标准化

### ✅ 3. ClinGen Hearing Loss VCEP 专家集 — **已确认要做(作"一致性验证"用,不是"预测准确率")**

**做什么**
拉 ClinGen Hearing Loss VCEP 评过的所有变体(预估 N=200-300),作为**专家 ACMG reasoning 的金标参考**。HL VCEP 已发 specifications 的基因:GJB2 / MYO6 / MYO7A / SLC26A4 / USH2A / KCNQ4 / COCH / TECTA(可能还有几个,要拉数据确定)。

**数据来源(两条都拉,前者作主)**
1. **ClinGen Evidence Repository**(erepo.clinicalgenome.org)— 详细 export,**包含每条 ACMG criterion (PS3 / PM2 / PP3 / BP4 ...) 的 fire 状态和 strength**,这是 VCEP 唯一不可替代的数据
2. **ClinVar 过滤** — `review_status="reviewed by expert panel" AND submitter="ClinGen Hearing Loss VCEP"` 作 sanity check

**🚨 关键定位:VCEP 不是 leakage-free 金标准**

讨论后确认 VCEP 大概率有数据泄露:
- 变体大概率在 train split / DVD / ClinVar pre-2024 里出现过
- LLM 训练数据 + retrieval 大概率有这些变体的文献
- 因此**不能拿 VCEP 当"模型预测准确率"的金标**(那是 #1 ClinVar post-2024 和 #2 MAVE 的角色)

**VCEP 的真正用途:专家 reasoning 一致性验证**
- 不比"预测对不对",比"**给出的 ACMG 证据 strength 跟专家是否对齐**"
- 即使模型背了"这变体是 LP",它仍然要给出 PS3/PM2/PP3 等每条规则的 strength,这一层无法靠背最终标签作弊
- VCEP 提供的**逐条 criterion 细节**是其他数据库没有的,这是核心价值

**3 个 leak-resistant 子集(按干净度排序)**

| 子集 | 怎么定义 | 预估 N | 干净度 |
|---|---|---|---|
| **3A. VCEP-overruled** | VCEP 改写了原 ClinVar 判读的变体(eg. 原 VUS,VCEP 改 LP) | 30-80 | **最高**(train 里是旧标签,模型答对就是重新推理) |
| **3B. VCEP-post-2024** | 2024 年之后才被 VCEP 评的变体 | 50-100 | 高(跟 #1 同理) |
| **3C. VCEP-novel** | VCEP 评的但不在 DVD / ClinVar pre-2024 里的纯新变体 | 20-50 | 最干净但 N 太小 |

**报数字策略(分两层)**

层 1 — **逐 ACMG 规则一致性**(主分析,最 leak-resistant)
- 不看最终 P/LP/VUS/LB/B 分类
- 比模型给的 PS3 / PM2 / BP4 / ... 各条 strength 跟 VCEP 专家给的是否对齐
- 报每条规则的 agreement rate
- **这个数字几乎不受标签泄露影响**,因为是比"中间推理过程"

层 2 — **最终分类一致性**(次分析,带子集分析)
- 在 VCEP-confirmed 子集 (N≈189):报 agreement,**但诚实声明该数字可能高估**(变体大概率在训练数据中)
- 在 VCEP-overruled 子集 (N≈58):报 agreement,**这是真·重新推理**,模型跟 VCEP 一致 = 抓到了专家级 nuance
- 在 VCEP-post-2024 子集 (N≈70):报 agreement,作辅助 prospective 数字

**论文里的写法(诚实版,审稿人挑不出毛病)**

> "我们在 ClinGen Hearing Loss VCEP 评的 N=247 变体上验证 LLM 推理与专家的一致性。**主分析**:逐 ACMG criterion 比对,模型给的 PS3/PM2/BP4 strength 跟 VCEP 专家一致率分别为 X/Y/Z%,说明 LLM 的 reasoning 跟人专家在结构和量级上对齐。**子集分析**:在 VCEP 改写了原 ClinVar 判读的 N=58 变体上,模型 81% 跟 VCEP 新判读一致(而非旧 ClinVar 标签),说明模型基于证据重新推理而非记忆标签。**诚实声明**:在 VCEP-confirmed 子集 (N=189) 上 agreement 达 95%,但该数字可能因训练数据重叠而高估。"

**实施步骤**
- [ ] **Step A** — 写 erepo / ClinVar 拉取脚本,output 每个 VCEP 变体的:gene、protein_change、最终分类、**逐 criterion strength**、原 ClinVar 判读、VCEP 评定日期
- [ ] **Step B** — 跟 train / val_temporal_extended / val_dvd_strong / val_holdgene_otof 去重 + 子集分组(3A/3B/3C)
- [ ] **Step C** — 加进 `step1_enrich/config.yaml` 作 split:`val_clingen_vcep`,跑 enrich pipeline
- [ ] **Step D** — 跑 `scripts/03_run.sh` + `scripts/04_aggregate.py`,**额外保存模型给的逐 criterion strength**(目前管线只输出最终分类,需要扩 output schema)
- [ ] **Step E** — 分层报数字:
  - 主分析(逐规则一致率)× 9 条 criteria
  - 次分析(最终分类一致率)× 4 个子集(全集 / 3A / 3B / 3C)
- [ ] **Step F** — 出图:逐规则 confusion matrix(模型 strength × VCEP strength)

**预估成本** 2-3 天 + ~$1 LLM 调用费

**风险**
- N 小(200-300),95% CI 会比较宽,只能说趋势
- HL VCEP 用基因特异性 ACMG 规则(eg. GJB2 BS1 阈值改成 0.0007),模型用通用规则 → 不一致时要 case-by-case 拆,这其实是 paper 一个有趣发现可以单独讨论
- erepo API 不稳定,export 可能要手工清理
- VCEP specifications 还在更新,要 freeze 一个版本号写进论文
- 模型 output 目前不输出逐 criterion strength,需要先扩 schema(Step D)

### ❌ 4. gnomAD 高频"presumed benign" — **删除**

**讨论结论**:删除。

**删除理由**
gnomAD AF 在管线里同时是**特征**(规则引擎用 AF 算 BA1/BS1;LLM prompt 也看 AF)和**标签**(拿"高 AF → 推定良性"作 ground truth) — **同一份数据当特征又当标签 = 循环验证**,逻辑硬伤改不了。

即使用 borderline AF 窗口让 BS1/BA1 不 fire,LLM 还是看到 AF 数值,ground truth 本身也是 AF 衍生的。审稿人会指出这点。

gnomAD 在管线里继续作 **enrich 阶段的 feature** 用,不进 paper validation。

### ✅ 5. 跟其他 ACMG 工具对比(InterVar / Franklin / Varsome)— **已确认要做(以后可改细节)**

**做什么**
在你**现有 3 个验证集**上(val_temporal_extended / val_holdgene_otof / val_dvd_strong),并行跑 InterVar(必做)+ Franklin(可选,加分)+ Varsome(跳过,商业贵),对比指标。**这是 zero-new-data, max-impact 的验证。**

**预期产出**
- 主表:每个 baseline 工具 × 3 split × {Sens, FPR, VUS rate, agreement with ClinVar, 计算时间, 单变体成本}
- VUS reclassification 子分析:InterVar 给 VUS 的子集上,你模型解决多少
- 错误模式 figure:4 象限混淆矩阵(你 × InterVar),抽 case study
- Ablation 防"不公平"指控:你模型关掉 LLM / PLM 也作 baseline

**能证明什么(强)**
- 直接展示 LLM/PLM 比纯规则工具的 value-add,这是 paper 最 defensible 的 contribution claim
- VUS 减少率(临床痛点)的硬数字
- 错误模式分析,case study 可以讲 LLM 哪些地方真贡献了

**不能证明什么**
- 不证明绝对正确,需要金标(#1 / #2 / #3)做最终裁判
- 工具版本敏感,要 freeze 版本号写论文

**实施步骤**
- [ ] **Step A** — pip install InterVar,本地跑 3 个 split(变体格式转 chr/pos/ref/alt 用 dbSNP / VEP)
- [ ] **Step B** — 申请 Franklin API,写 wrapper 处理速率限制(免费 tier ~100/小时,3000 变体要跑 30 小时)
- [ ] **Step C** — 你模型的 ablation:跑两遍 — (a) 完整管线 (b) 关 LLM + 关 PLM(只剩规则)
- [ ] **Step D** — 出主表 + 错误模式 4 象限 figure + VUS reclassification 子分析

**实施成本** 1-2 天最小可用版(只 InterVar),1 周完整版(+ Franklin)

**风险**
- 变体格式转换会丢一些(没 dbSNP 映射的)
- "公平性"争议:如果 baseline 没拿到 HHL PLM 信号,有人说不公平 → 用 ablation 应对
- Franklin rate limit 是工程瓶颈
- 工具更新频繁,要 freeze 版本

**备注:细节以后可改(论文写到一半时确定 baseline 工具的最终选择和阈值)**

### ❌ 6. 专家盲评 — **放弃**

**讨论结论**:放弃。

**放弃理由**
- 关键瓶颈是"找到合适的合作专家",目前没有渠道
- 即使做精简版(50 变体 × 2 专家 × Likert),从邀请到拿到结果通常 2-3 个月
- 找不到合适专家硬推不出来,随便挑做的反而会被审稿人质疑代表性
- #1 + #2 + #3 + #5 已经够 paper 用,缺这一项不致命

**未来如果碰到合适的合作专家可以再考虑**(精简版方案见 git history)

---

## 决策日志

- **2026-05-03** — 确认要加 ClinVar 时间增量 (#1),前置必须做完整数据泄露审计
- **2026-05-03** — 确认要加 MAVE/DMS (#2),A/B 分组报数字策略;放弃"反作弊"思路(retrieval 物理上拿不到单变体 score)
- **2026-05-03** — 确认要加 ClinGen HL VCEP (#3),**定位为"专家 reasoning 一致性验证"而非"预测准确率"**;承认有数据泄露,通过逐 criterion 比对 + 3 个 leak-resistant 子集来洗干净
- **2026-05-03** — 删除 gnomAD (#4),原因:AF 同时是特征又是标签的循环验证
- **2026-05-03** — 确认要加 ACMG 工具对比 (#5),细节以后可改
- **2026-05-03** — 放弃专家盲评 (#6),原因:无合作专家渠道,且 #1/#2/#3/#5 已够用
