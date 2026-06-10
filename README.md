# OtoVCE

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Paper](https://img.shields.io/badge/paper-under%20review-orange.svg)]()

**A mechanism-aware language-model evidence layer for hereditary hearing-loss variant interpretation.**

---

## Overview

In clinical genetics, a **Variant of Uncertain Significance (VUS)** is a genetic change whose effect on disease risk cannot be confidently determined. For patients and families, a VUS result is deeply frustrating — neither a clear diagnosis nor a clean bill of health. In hereditary hearing loss — one of the most genetically heterogeneous conditions, with over 100 causative genes — VUS are extremely common. Conventional rule-based ACMG/AMP classification engines frequently stall on missense variants because the available evidence is scattered across thousands of papers, databases, and functional assays, and because the molecular mechanisms that cause hearing loss vary dramatically from gene to gene.

**OtoVCE** addresses this bottleneck directly. It is a phenotype-aware ACMG/AMP framework that deploys a large language model (LLM) as a *structured evidence extractor* — not an end-to-end classifier. When a conventional rule engine leaves a missense variant as a VUS, OtoVCE:

1. Retrieves literature from **five complementary sources**.
2. Prompts the LLM under the **Brnich 2020 functional-evidence rubric**, using a hearing-loss-specific protein language model (HL-PLM) mechanism prediction as interpretive context.
3. Returns **Brnich-graded PS3, BS3, and PS4 strength assignments** with PubMed-verified citations — not free-text opinions.
4. Feeds those graded strengths into a **Tavtigian Bayesian aggregation scheme** that maps the variant to one of the five ACMG/AMP pathogenicity classes.

The result is a pipeline that is both auditable (every claim is backed by a cited PMID) and clinically actionable (VUS that accumulate enough evidence are rescued to a confident classification).

---

## Why OtoVCE?

| Feature | Benefit |
|---|---|
| **Mechanism-aware prompting** | Paired A/B comparison on 1,930 VUS shows ΔAUC +0.18 (95 % CI 0.16–0.20) vs. a generic prompt |
| **Near-zero hallucination** | 0 % hallucination rate across 3,185 cited PubMed identifiers |
| **Clinical VUS rescue** | 211 of 2,389 VUS flagged as easy-rescue candidates with 98.1 % precision |
| **Transparent rule engine** | 17 ClinGen Hearing Loss VCEP rules, four-level strength scale, cofire safeguard |
| **Validated across four cohorts** | Held-out temporal benchmark, gene-level generalisation, external curatorial provenance, memorisation defence |

---

## Headline Results

- **AUC 0.997**, 93.6 % sensitivity at FPR = 1 % on the held-out post-2024 ClinVar cohort
- Lead preserved on all three additional cohorts (AUC 0.993, 0.917, 0.976)
- Mechanism-aware vs. generic prompt on 1,930 VUS — **ΔAUC +0.18** (95 % CI 0.16–0.20)
- **211 of 2,389 VUS** flagged as easy-rescue with 98.1 % precision
- Cohen's κ = 0.57 with ClinGen-VCEP expert curation
- **0 % hallucination** across 3,185 cited PubMed identifiers

---

## Installation

**Requirements:** Python 3.8+, a `DEEPSEEK_API_KEY` for the LLM evidence stage.

```bash
git clone https://github.com/pipi0616/OtoVCE.git
cd OtoVCE
pip install -e .
```

Set your API key before running the LLM stage:

```bash
export DEEPSEEK_API_KEY="your_key_here"
```

---

## Quick Start

Run a single variant through the full pipeline:

```bash
# Step 1: Enrich with predictors, population frequencies, and HL-PLM scores
python -m step1_enrich.run

# Step 2: Apply the ClinGen Hearing Loss VCEP rule engine
python -m step2_rules.run

# Step 3: Run the mechanism-aware LLM evidence layer (requires DEEPSEEK_API_KEY)
python -m step3_llm.run

# Step 4: Aggregate evidence and assign ACMG/AMP class
python -m step4_outputs.run
```

To reproduce all manuscript figures from scratch, also run:

```bash
python step5_experiments/run_all.py
python step5_figures/make_all_figures.py
```

---

## Pipeline Overview

```
step1_enrich    →  step2_rules    →  step3_llm        →  step4_outputs
multi-source       HL-VCEP rule       Tier-1 lookup +     Tavtigian
enrichment         engine             mechanism-aware     Bayesian
(predictors,       (17 rules)         LLM evidence        aggregation +
gnomAD,                               layer +             5-class call
UniProt,                              5-source
HL-PLM)                               retrieval
```

| Directory | Description |
|---|---|
| **step1_enrich/** | Multi-source enrichment: REVEL, AlphaMissense, EVE, ESM1b, CADD, PrimateAI, gnomAD, UniProt, HL-PLM |
| **step2_rules/** | ClinGen Hearing Loss VCEP rule engine — 17 rules, four-level strength scale, cofire safeguard |
| **step3_llm/** | Mechanism-aware LLM evidence layer — Tier-1 whitelist lookup, five-source retrieval, Brnich-rubric prompting, PubMed-citation audit |
| **step4_outputs/** | Tavtigian Bayesian aggregation and five-class ACMG/AMP assignment |
| **step5_experiments/** | Validation analyses: held-out ClinVar, OTOF gene-leave-out, DVD strong-evidence, memorisation defence, A/B mechanism-cue comparison, ClinGen-VCEP concordance, decision-curve analysis |
| **step5_figures/** | Figure-generation scripts (6 main + 6 supplementary) |
| **src/** | Shared utilities |
| **docs/** | Design notes and project log |

---

## Validation Cohorts

| Cohort | N | Source | Purpose |
|---|---|---|---|
| Post-2024 ClinVar | 1,885 | ClinVar (LastEvaluated > 2024-01) | Held-out temporal benchmark |
| *OTOF* | 205 | ClinVar (gene held out of PLM training) | Gene-level generalisation |
| DVD strong | 2,835 | Deafness Variation Database v9 | External curatorial provenance |
| PLM-training (rules off) | 8,096 | PLM training set, PLM-derived ACMG rules disabled | Memorisation defence |

---

## Citation

If you use OtoVCE in your research, please cite:

> Ye S., Chen P. OtoVCE: a mechanism-aware language-model evidence layer for hereditary hearing-loss variant interpretation. *Under review*.

---

## License

MIT. See [LICENSE](LICENSE).

**Corresponding author:** Peng Chen — cpeng960@gmail.com
