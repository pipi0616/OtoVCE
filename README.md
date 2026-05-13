# OtoVCE

**A mechanism-aware language-model evidence layer for hereditary
hearing-loss variant interpretation.**

OtoVCE is a phenotype-aware ACMG/AMP framework that uses a large
language model as a *structured evidence extractor* rather than
an end-to-end classifier.  For missense variants in hearing-loss
genes that conventional ACMG/AMP rule engines leave as Variants
of Uncertain Significance (VUS), OtoVCE retrieves literature
from five complementary sources and prompts the language model
under the Brnich 2020 functional-evidence rubric, with a
hearing-loss-specific protein-language-model mechanism head as
context.  The model returns Brnich-graded PS3, BS3 and PS4
strength assignments together with PubMed-verified citations.
Rule and language-model strengths are aggregated under a
Tavtigian Bayesian scheme and mapped to the five ACMG/AMP
classes.

This repository contains the source code that accompanies the
manuscript *"OtoVCE: a mechanism-aware language-model evidence
layer for hereditary hearing-loss variant interpretation"*
(Shaopei Ye, Peng Chen; under review).

## Pipeline overview

```
step1_enrich    →  step2_rules    →  step3_llm        →  step4_outputs
multi-source       HL-VCEP rule       Tier-1 lookup +     Tavtigian
enrichment         engine             mechanism-aware     Bayesian
(predictors,       (17 rules)         LLM evidence        aggregation +
gnomAD,                                layer +              5-class call
UniProt,                               5-source
HL-PLM)                                retrieval
```

- **step1_enrich/** — multi-source variant enrichment (REVEL,
  AlphaMissense, EVE, ESM1b, CADD, PrimateAI, gnomAD, UniProt,
  HL-PLM)
- **step2_rules/** — ClinGen Hearing Loss VCEP rule engine (17
  rules, four-level strength scale, cofire safeguard)
- **step3_llm/** — mechanism-aware language-model evidence layer
  (Tier-1 whitelist lookup, five-source literature retrieval,
  Brnich-rubric prompting, PubMed-citation audit)
- **step4_outputs/** — Tavtigian Bayesian aggregation and
  five-class assignment
- **step5_experiments/** — validation analyses (held-out ClinVar,
  *OTOF* gene-leave-out, DVD strong-evidence, PLM-training
  memorisation defence, paired A/B mechanism-cue comparison,
  ClinGen-VCEP concordance, decision-curve analysis, ClinVar
  external audit)
- **step5_figures/** — figure-generation scripts for the six main
  and six supplementary figures
- **src/** — shared utilities used by every step
- **scripts/** — pipeline driver scripts and one-off analyses
- **analysis/** — exploratory analysis scripts
- **docs/** — design notes and project log

## Validation cohorts

The framework was evaluated on four cohorts of pre-classified
hearing-loss missense variants:

| Cohort | N | Source | Purpose |
|---|---|---|---|
| post-2024 ClinVar | 1,885 | ClinVar (LastEvaluated > 2024-01) | Held-out temporal benchmark |
| *OTOF* | 205 | ClinVar (gene held out of PLM training) | Gene-level generalisation |
| DVD strong | 2,835 | Deafness Variation Database v9 | External curatorial provenance |
| PLM-training (rules off) | 8,096 | PLM training set, PLM-derived ACMG rules disabled | Memorisation defence |

## Headline results

- AUC 0.997, 93.6 % sensitivity at FPR = 1 % on the held-out
  ClinVar cohort
- Lead preserved on all three additional cohorts (AUC 0.993,
  0.917, 0.976)
- Paired A/B comparison of the mechanism-aware vs generic prompt
  on 1,930 VUS attributes the literature-evidence layer's
  contribution to the mechanism cue (ΔAUC + 0.18, 95 % CI
  0.16 – 0.20)
- Clinical workflow: 211 of 2,389 VUS flagged as
  *easy-rescue* with 98.1 % precision; Cohen's κ = 0.57 with
  ClinGen-VCEP curation; 0 % hallucination across 3,185 cited
  PubMed identifiers

## Reproducing the figures

The validation cohorts (CSV / parquet) and pipeline outputs are
deposited on Zenodo (DOI to be assigned at release).  With the
data archive downloaded and unpacked into `data/`, running the
end-to-end pipeline reproduces every main and supplementary
figure:

```
python -m step1_enrich.run   # multi-source enrichment
python -m step2_rules.run    # ClinGen HL-VCEP rule engine
python -m step3_llm.run      # Tier-1 lookup + Tier-2 LLM evidence
python -m step4_outputs.run  # Tavtigian aggregation + 5-class call
python step5_experiments/run_all.py
python step5_figures/make_all_figures.py
```

(The pipeline expects a `DEEPSEEK_API_KEY` environment variable
for the Stage-3 language model.)

## Citation

If you use OtoVCE, please cite the accompanying manuscript:

> Ye S., Chen P.  OtoVCE: a mechanism-aware language-model
> evidence layer for hereditary hearing-loss variant
> interpretation.  *Under review*.

## License

MIT.  See `LICENSE`.

## Contact

**Corresponding author**: Peng Chen, Department of
Otorhinolaryngology, Meishan People's Hospital, Sichuan, China —
cpeng960@gmail.com.
