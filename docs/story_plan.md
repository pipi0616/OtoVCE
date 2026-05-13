# Paper Narrative / Story Plan

> 目标:决定 paper 主打什么故事,而不是简单"我们 AUC 比 X 高"。
> 背景:variant interpretation 领域 P/B AUC 已饱和(AlphaMissense 0.94, EVE 0.92, REVEL 0.90),再做 1-2% 提升 reviewer 不 care。**narrative 必须换轨**。
>
> 验证策略见 [validation_plan.md](validation_plan.md)。

---

## 5 个候选故事

| # | 故事 | 一句话讲法 | 评分 / 角色 |
|---|---|---|---|
| **A** | **VUS 解决率** | "把 VUS 率从 38% 降到 12%,新分类准确率 88%" | ★★★★★ **主线** |
| **B+D** | **OTOF / AAV Case Study**(合并) | "OTOF 上展示 LLM 同时输出致病性 + mechanism + AAV-eligibility,作为基因疗法决策输入" | ★★★ **Case study,不当主线** |
| **C** | **Reasoning + Interpretability** | "AI 像专家一样写 ACMG 推理 + 文献引用,citation hallucination < 5%" | ★★★★ **次结果**(支撑 A) |
| **E** | **Hard Cases / 失败模式分析** | "InterVar 在罕见基因 / novel residue / 预测器冲突 3 类变体上系统失败,我们 LLM 补漏" | ★★★★ **次要结果 + case studies** |

**最终推荐组合**:
- **A 主线** — VUS resolution
- **B+D 合并 case study** — OTOF + AAV news hook,不依赖 mechanism 准确率 claim
- **C 次结果** — Reasoning + interpretability,支撑 A("不仅减 VUS,还给可读理由"),Results 中段 + Discussion
- **E 次要结果 + case studies** — Failure mode analysis,Results 一节 "Where LLM helps and where it doesn't"

---

## ✅ 故事 A 拷问 — VUS 解决率

> "我们把临床 VUS 率从 38% 降到 12%,且新分类准确率 88%"

### 1. 真实性

**理论上 yes** — LLM 拉文献能给"证据不足"的变体补上 PS3 / PM5 推理链,把 VUS 推过 LP 阈值。
**但实际数字必须实跑才知道**。可能是 38%→12%(精彩),也可能 38%→32%(没故事)。
⚠️ **不要先把 paper claim 写出来,先 pilot**。

### 2. 证据来源(VUS → P/LP 能验,VUS → B/LB 验不动)

| 重分类方向 | Ground truth | 能验吗 |
|---|---|---|
| VUS → P/LP | #1 ClinVar post-2024 重分类 + #3 VCEP 重审 + #2 MAVE | **能验** |
| VUS → B/LB | ClinVar 几乎不会把 VUS 改成 Benign | **难验** |

→ 故事 A 实际只能讲半边。VUS → P/LP 报实数字;VUS → B/LB 只能讲"模型给了 confident benign reasoning",不能独立验证。

### 3. 反方质疑(必须能回答的 5 个问题)

- **Q1: 是不是靠降阈值减 VUS?**
  → 必须同时报 FPR。如 FPR 不变(5%→5%)且 sens 上升,才证明不是阈值游戏。**这是硬底线**。
- **Q2: 解决的是不是只有简单 VUS(差一条证据就到 LP)?**
  → 按"原 VUS 离阈值距离"分层报。Hard VUS(证据冲突 / novel residue / 罕见基因)上单独看。
- **Q3: ClinVar 后续重分类**本身有 lag、有偏见,拿什么验证你重分类对?
  → 三角验证:ClinVar update + VCEP 重审 + MAVE。三个独立来源都同意才算"基本对"。能验证的子集 ≈ 100-300 个,不是几千。
- **Q4: LLM 是不是自信地胡说?VUS 之所以是 VUS 就是证据不够。**
  → 必须报 calibration:模型 confidence 跟实际命中率匹配吗。confidence>0.9 子集命中率<60% 就是 over-confident,故事翻车。
- **Q5: VUS 减少是 PLM 干的,LLM 没贡献?**
  → Ablation 必须做:关 LLM 后 VUS 率多少。

### 4. 最强 vs 最弱版

**最强版**(数字给力时)
> "在 val_temporal_extended (N=1885) 上 VUS 率从 InterVar 的 38% 降到 12%,FPR 不变(5%→6%)。解决的 VUS 中 187 个被 2024+ ClinVar 重分类,我们与新分类一致率 84% (InterVar 51%, p<0.001)。Ablation:关 LLM 后 VUS 率回升 28%。"

**最弱版**(数字一般)
> "简单 VUS 子集 (N=420) 减少 VUS 率 X%,hard VUS 子集表现与 InterVar 相当。VUS → B/LB 重分类无法独立验证。"

最弱版还能发,但**降级,不再当主标题**。

### 5. 死亡点

**如果 VUS 减少的同时 sens 也涨**(P/LP 误判 benign,FN 增多)— 故事翻。意味着模型不是"解决 VUS",而是"自信地把致病变体判成良性"。
→ **30-40% 概率掉到最弱版**,必须先 pilot 看数字再 commit。

### 6. 评分

| 维度 | 评分 |
|---|---|
| 临床意义 | ★★★★★ |
| 数据可得性 | ★★★★(#1 + #5 直接出) |
| 验证可行性 | ★★★ |
| 风险(掉到最弱版的概率) | 中等 30-40% |
| 不可替代性 | ★★★★ |

### 7. 必跑的 pilot(commit 前必须做)

- [ ] 在 val_temporal_extended 上,跑现有完整管线 + InterVar
- [ ] 算各自 VUS 率 + Sens + FPR
- [ ] **如果 VUS 减少 ≥ 15 个百分点 + FPR 不涨 + Sens 不掉**:故事 A 主线 commit
- [ ] **否则**:降级 supplementary,主线换故事

---

## ✅ 故事 B+D 合并拷问 — OTOF / AAV Case Study

> "我们在 OTOF (N=205) 上展示模型如何同时输出致病性 + mechanism + AAV-eligibility,作为下游基因疗法决策的输入。"
> **定位:case study,不当主线**

### 1. 为什么 B 和 D 合并

- B 单独:mechanism prediction 缺 ground truth,验证不动 ★★ 死亡率 50-60%
- D 单独:AAV-eligibility 实际大部分由 ACMG 致病性决定,mechanism 只在 fringe case 加分,N 很小
- 合并:OTOF + AAV news hook 撑场面,**不依赖 "mechanism 三分类准确率" 这种验不动的 claim**

### 2. 真实性 — 比初版评估低一档

**临床背景真**:
- AAV-OTOF: Akouos AK-OTOF 2024 Phase 1 数据公布,Decibel DB-OTO 同期,FDA fast-track
- 是 HL 领域最热的临床新闻,paper 出版时(2026-2027)预期是 hot topic

**但 ML 在里面真正能加的价值不如想象的大**:
- AAV-OTOF 入组标准 = "biallelic OTOF pathogenic" — 主要靠 ACMG 致病性
- OTOF 致病变体 ~95% 是 LOF(stop/frameshift/splice obvious;C2 domain missense 也是 LOF)
- DN-acting OTOF 变体生物学上罕见(otoferlin 是 monomer,DN 没基础)
- mechanism 预测真正有用的子集:温度敏感型 (Y730H 等,N<10) + 部分功能保留 missense (N=30-50)

### 3. 故事弱在哪 — 主因是数据

按贡献度排:

| 原因 | 占比 | 性质 |
|---|---|---|
| **Mechanism 数据稀缺** — 全 HL 领域 systematic mechanism 数据 < 200 变体 | 70% | **领域客观限制,改不了** |
| **Mechanism 数据脏** — 文献注释不一致;DN label 多来自"显性家系"间接推断,跟 PLM 训练循环 | 15% | **改不了** |
| **OTOF 结构性简单** — 95% LOF,mechanism 区分度本来就低 | 15% | 生物学事实 |

**这个领域 mechanism wet-lab 数据稀缺是客观限制,ML 巧妇难为无米。**

### 4. 修正后的论文写法

**不要写**:
- ❌ "AI 决定治疗策略"
- ❌ "Mechanism 预测准确率 X%"

**改成 case study,3 段处理**:

**Results 一节(case study)**
> "我们在 OTOF (N=205) 上展示模型同时输出:致病性、推断 mechanism、AAV-eligibility 标志。3 个 illustrative cases:
> - p.Q829X(明确 LOF,AAV-eligible)
> - p.Y730H(温度敏感型,需 thermal management 而非 AAV)
> - p.[novel missense in C2A](borderline,模型推 partial LOF,需进一步验证)"

不报量化 mechanism 准确率,报"模型生成的结构化报告"。

**Discussion 一段(framing)**
> "随着 AAV-OTOF 进入临床,自动化 + 可解释的 variant interpretation 报告将成为 critical infrastructure。我们的工作展示了原型系统,但 mechanism prediction 的定量 benchmark 受限于当前 HL 领域 wet-lab mechanism 数据的稀缺(全 167 基因 systematic data < 200 变体)。**我们呼吁建立类似 MaveDB 的 HL-specific mechanism database**。"

**承认领域局限比假装搞定要可信得多。**

**Future work 一段**
> "扩展到 AAV-target HL 基因 panel(GJB2, MYO7A, TMPRSS3, USH2A)的 mechanism + eligibility 预测,需更多 wet-lab mechanism ground truth。"

### 5. 反方质疑(已修正)

| 质疑 | 我们的诚实回答 |
|---|---|
| AAV-OTOF eligibility 主要靠 ACMG 致病性,你 ML 必要在哪? | 在 fringe case(温敏型 / partial LOF)。Main contribution 是**自动生成结构化报告**,不是 mechanism 预测 |
| OTOF mechanism 几乎都是 LOF,mechanism 三分类怎么验证? | 不报三分类准确率。报 "LOF strength vs MAVE functional damage" 相关性(连续值,可信) |
| N=205 太小,临床 claim 撑不起来? | 不报临床 claim,改 case study |
| 数据从哪来?怎么知道你的 AAV-eligibility 标准对? | 老实说 "no consensus dataset",这是领域问题,我们呼吁建立 |
| timing 风险(AAV-OTOF 临床进展可能快过 paper) | 外部风险,不可控;但 2026-27 出版时是 hot topic 概率高 |

### 6. 评分(修正版)

| 维度 | 评分 |
|---|---|
| 临床意义(news hook 价值) | ★★★★ |
| 数据可得性 | ★★(mechanism 数据稀缺) |
| 验证可行性 | ★★(改成 case study 后避开了验证难点) |
| 风险(掉到完全没用的概率) | **低**(降到 case study 后,不依赖 mechanism 准确率) |
| 不可替代性 | ★★★★★(没人系统做过) |
| **paper 价值(case study 角色)** | ★★★ |

降级到 case study 后,**风险低、不可替代、news hook 强**。即使 mechanism 验证不动,这一节仍然有 paper 价值。

### 7. 必跑的 pilot(commit case study 前)

- [ ] 在 val_holdgene_otof (N=205) 上跑现有完整管线,看 LOF strength / mechanism 输出分布
- [ ] 找 3-5 个 illustrative cases(明确 LOF / 温敏型 / borderline missense),手工核对模型输出是否合理
- [ ] **如果 illustrative cases 模型输出合理**:case study commit
- [ ] **否则**:连 case study 都放弃,B+D 整段从 paper 删

---

## ✅ 故事 C 拷问 — Reasoning + Interpretability(次结果,支撑 A)

> "我们模型产出 ACMG-compliant 推理 + 真实 PMID 引用,citation hallucination < 5%,VCEP per-criterion agreement ~78%。"
> **定位:次结果,Results 中段 + Discussion**

### 1. 真实性

- 模型确实输出结构化 ACMG reasoning + PMID 引用,这是它存在的全部 raison d'être
- 但"reasoning 质量好"是另一回事 — 这是真正难的地方
- 之前我们放弃了 #6 专家盲评,所以 reasoning quality 的"金标"没了,要靠其他证据组合

### 2. 证据来源(去掉 #6 后剩下的)

| 能做什么 | 测什么 | 干净度 |
|---|---|---|
| #3 VCEP per-criterion 比对 | 模型 PS3/PM2/PP3 strength vs 专家 strength | ★★★★ |
| **Citation hallucination 审计** | 引用的 PMID 是否真存在 + 摘要是否真支持 claim | ★★★★★ |
| Reasoning 内部一致性 | PS3 reasoning 跟 PS3 strength 是否对应 | ★★★ |
| Counterfactual perturbation | 改变体属性,reasoning 是否相应改变 | ★★★(创新但难做) |

**核心可信验证主要靠 #3 + hallucination 审计两条**。

### 3. 反方质疑(5 个,新增一个 LLM 特有的)

- **Q1: 其他工具也有 interpretability(REVEL feature attribution / AlphaMissense)。你哪里不同?**
  → 你给的是 **ACMG-format**(临床直接能用)+ **真实文献引用**(不是 feature 重要性)。这是临床可用的 interpretability,不是 ML 可解释性。
- **Q2: Black-box concern 你工具真解决了吗?**
  → 老实回答:解决了一部分(可读 ACMG 推理),没完全解决(LLM 内部决策仍不透明,见 Q5)。
- **Q3: Citations 会不会 hallucinate?**
  → **必须审计**。抽样 N=200 引用,grep PMID 真实性 + 摘要内容是否支持 claim。
  → 若 hallucination < 5%,故事 C 立得住;> 10% 翻车。**这个数字必须进 paper**。
- **Q4: ACMG-format 输出只是 UI 选择,不是科学贡献?**
  → 反驳:**enable clinical workflow integration**(直接进 lab 报告)。加测 lab time-saving 实验更强,但要合作伙伴。
- **Q5(LLM 特有,严重):reasoning 是真 reasoning 还是 post-hoc rationalization?**
  → LLM-as-classifier 根本问题。"解释好看" ≠ "解释忠实"(faithful)
  → 测法:counterfactual perturbation。但这是 interpretability research 方法,不是 variant interpretation 论文标配
  → **诚实承认这个限制是上策**,放 Discussion limitations 节

### 4. 最强 vs 最弱版

**最强版**
> "VCEP 247 变体上,逐 criterion agreement: PS3=78%, PM2=85%, PP3=82%, BS1=91%, BP4=76%。Citation hallucination rate(N=200 抽样): 3.5% 引用不被摘要支持,1% PMID 不存在。Counterfactual:扰动 REVEL ±0.3,52% 案例 reasoning 相应调整,提示推理与决策部分对齐。"

**最弱版**
> "模型输出结构化 ACMG 推理。Reasoning quality 定量评估受限于无大规模专家评测。Citation hallucination rate < 10%。"

最弱版还能讲,放 results 中段 + discussion 提局限。

### 5. 死亡点

| 死亡点 | 概率 |
|---|---|
| Citation hallucination > 10% | 20%(LLM-with-retrieval 通常较好) |
| VCEP per-criterion agreement < 60% | 25% |
| Reasoning 被指为 post-hoc rationalization | **必然存在**,用诚实承认应付 |

**累计:故事 C commit 风险 30-35%**,中等。

### 6. 评分

| 维度 | 评分 |
|---|---|
| 临床意义 | ★★★★ |
| 数据可得性 | ★★★★ |
| 验证可行性 | ★★★(去掉 #6 后变中等) |
| 风险 | 中等 30-35% |
| 不可替代性 | ★★★★(LLM 独占,纯 ML 工具做不了) |

### 7. 在 paper 里的定位

**不当 main result,作 A 的支撑**:
- **Results 中段**:报 VCEP per-criterion agreement(借 #3 数据)+ citation hallucination 审计数字
- **Methods 一节**:展示一个 illustrative reasoning trace(完整 ACMG report 一例),配上 PMID 链接
- **Discussion 一段**:framing "interpretability 是 LLM 不可替代优势,faithfulness 限制存在 (Q5),future work"

C 跟 A 配合:**不仅减 VUS,还给可读减 VUS 理由** — 这是组合拳,比 A 单独更打动人。

### 8. 必跑的 pilot(commit 前)

- [ ] 抽样 200 个 LLM 输出,审计 PMID 真实性 + 摘要支持度
- [ ] **如果 hallucination rate < 10%**:故事 C commit 当次结果
- [ ] **否则**:大问题,需先修 retrieval pipeline 或换 LLM
- [ ] (可选)在 VCEP 子集上跑 per-criterion agreement,如 > 70% 则更强

---

## ✅ 故事 E 拷问 — Hard Cases / 失败模式分析(次要结果 + case studies)

> "InterVar 在 3 类变体上系统失败:罕见基因 / novel residue / 预测器冲突。我们 LLM 推理能补这些漏洞。"
> **定位:Results 一节 "Where LLM helps and where it doesn't"(正文,不是 supplementary)**

### 1. 真实性

完全在 #5 InterVar 比对结果上做 post-hoc 分析,4 象限混淆矩阵天然出来。**零新数据,风险最低**。

### 2. 数据来源

- val_temporal_extended (N=1885) 跑两边(你 vs InterVar)
- 抽 disagree 子集
- 按 a priori hypothesis 分类
- 报每类 N + accuracy

### 3. A priori hypothesis(必须先写下,才不被骂 cherry-pick)

| Hypothesis | 预期 InterVar 失败原因 | 预期 LLM 补救机制 |
|---|---|---|
| H1: 罕见基因(<10 published variants) | InterVar 缺 PS1/PM5 reference | LLM PubMed retrieval 补 mechanistic 证据 |
| H2: Novel residue(无同位 PS1/PM5 ref) | InterVar 倾向给 VUS | LLM 通过 mechanism reasoning 给 P/LP |
| H3: 预测器冲突(REVEL > 0.7 但 CADD < 25) | InterVar 卡 VUS | LLM 综合 evidence 解决 |

**必须 commit 后再看数据**,而不是看了数据再 fit hypothesis。

### 4. 反方质疑(5 个)

- **Q1: Failure mode analysis 只是 exploratory?**
  → 反驳:**a priori hypothesis + 验证** = confirmatory。前提是 hypothesis 先写下。
- **Q2: Cherry-picked cases?**
  → 防御:**完整披露 4 象限 N**,展示 "你独输" case 同样多。
- **Q3: Categories 是 post-hoc?**
  → 用上面 3 个 a priori hypothesis 应对。
- **Q4: Sample size in 有意思 categories 太小?**
  → disagree 子集 N=200,分 3 类后每类 ~60。**用 case study + descriptive stats,不追 p-value**。
- **Q5: Failure modes 太基因特异?**
  → 必须按"是否单基因"分析,跨基因 generalizable 才算贡献。

### 5. 最强 vs 最弱版

**最强版**(a priori hypothesis + 跨基因验证全部成功)
> "我们 a priori 提出 3 个 InterVar 失败模式 hypothesis,在 val_temporal_extended N=1885 上验证:
> (1) 罕见基因(<10 文献): InterVar 准确率 53% (N=87),我们 78% (p=0.001)
> (2) Novel residue: InterVar 65% 给 VUS,我们 38% 给 P/LP 且准确率 81%
> (3) 预测器冲突: InterVar 60% 给 VUS,我们用 LLM mechanism reasoning 解决,准确率 73%
> 这 3 类 cover 23% 变体但 41% 的 disagreement cases。"

**最弱版**(只挑 case study)
> "5 个 illustrative variants 我们模型成功超越 InterVar (案例 1-5),5 个共同失败 (案例 6-10)。LLM-driven mechanism reasoning 是主要 distinction factor。"

最弱版也能放 paper,作 results 一节 "case studies"。

### 6. 死亡点

| 死亡点 | 概率 |
|---|---|
| Failure modes 不构成 coherent categories | 20% |
| 跨基因不泛化 | 25% |
| "你独输"案例多到掩盖独赢 | 15% |

**累计:故事 E commit 风险 < 25%。所有故事中风险最低**。

### 7. 评分

| 维度 | 评分 |
|---|---|
| 临床意义 | ★★(educational,不直接临床) |
| 数据可得性 | ★★★★★(零新数据,#5 跑完就有) |
| 验证可行性 | ★★★(质性 + 部分量化) |
| 风险 | **低 < 25%** |
| 不可替代性 | ★★★(每个 paper 都做,但 LLM-driven 角度新) |

### 8. 在 paper 里的定位

**Results 一节 "Where LLM helps and where it doesn't"**(不是 supplementary,是正文)

理由:
- paper self-awareness 体现 — 不只讲赢,还讲输
- "你独输"诚实展示 → reviewer credibility 大幅提升
- 是 A 主线的天然补充 — VUS 减少率告诉"我们多好",failure modes 告诉"我们好在哪"

**写法**:
- 一张 4 象限 figure(N + 准确率)
- 表格列 3 个 a priori hypothesis 各自验证
- 6 个 case studies(3 个独赢、3 个独输),每个变体配 LLM reasoning trace 截图

### 9. 必跑的 pilot

- [ ] #5 InterVar 跑完后,直接出 4 象限 confusion matrix
- [ ] 写下 3 个 a priori hypothesis(commit 后才看数据)
- [ ] 在数据上验证每个 hypothesis 的 N 和 accuracy
- [ ] **如果 3 个中至少 2 个数字方向正确**:E commit 当 results 节
- [ ] 否则:降到 supplementary,只放 case studies

---

## 决策日志

- **2026-05-03** — 识别"P/B AUC 故事性弱"问题,列出 5 个候选 narrative
- **2026-05-03** — 故事 A (VUS 解决率) 拷问完成,pilot 通过才 commit
- **2026-05-03** — 故事 B 和 D 合并为 OTOF/AAV case study,**降级,不当主线**;主因是领域 mechanism wet-lab 数据稀缺(领域客观限制),次因是 OTOF 本身 mechanism 简单
- **2026-05-03** — 故事 C 拷问完成,**作次结果支撑 A**(组合拳:不仅减 VUS,还给可读理由);Citation hallucination 审计是 commit 前置
- **2026-05-03** — 故事 E 拷问完成,**作次要结果 + case studies**(Results 一节 "Where LLM helps and where it doesn't");风险最低,a priori hypothesis 必须先 commit 才看数据
- **2026-05-03** — 全部 5 个故事讨论完成,最终组合:A 主线 / C 次结果 / B+D case study / E 次要结果
