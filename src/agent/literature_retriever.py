"""Literature retrieval for variant-level evidence.

Strategy (maximise LLM evidence coverage):

  1. DVD-curated PMIDs        — expert-linked, highest precision
  2. PubMed multi-query       — gene + variant (1-letter and 3-letter)
  3. PMC full-text search     — finds variants mentioned in paper BODY
                                (critical for papers like Wasano 2019
                                where variant data is in supplementary
                                tables not abstracts)

For each retrieved PMID we harvest:
  - title
  - abstract
  - methods section (if PMC full text available)
  - variant-specific context passages (±400 chars around any mention
    of the variant in body text)

All content is sent to the LLM evaluator.
"""

from __future__ import annotations
from pathlib import Path

import pandas as pd

from .pubmed import (
    search_pubmed_multi,
    search_pmc_fulltext,
    search_litvar2,
    fetch_pubmed_abstract,
    fetch_pubmed_methods,
    extract_variant_context,
)
from .gene_functional_papers import (
    get_whitelist_pmids, is_meta_reference, describe_whitelist_paper,
)


CACHE = Path("/Users/pipi/Projects/QAFI_Paper/hearing_agent/data/cache")


def lookup_dvd_pmids(gene: str, protein_change: str) -> list[str]:
    """Look up DVD-curated PMIDs for a variant across enriched parquets."""
    for split in ["val_dvd_strong", "val_temporal_extended",
                  "val_holdgene_otof", "train", "vus_pool"]:
        path = CACHE / f"enriched_{split}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        m = df[(df.gene == gene) & (df.protein_change == protein_change)]
        if len(m) and pd.notna(m.iloc[0].get("dvd_pmids")):
            pmids_str = str(m.iloc[0]["dvd_pmids"])
            pmids = [p.strip() for p in pmids_str.split(",") if p.strip().isdigit()]
            return pmids
    return []


def retrieve_literature(gene: str, protein_change: str,
                        disease_context: str = "hearing loss",
                        max_pmids: int = 10,
                        verbose: bool = False,
                        maxdate: str | None = None) -> list[dict]:
    """Return a list of literature records for a variant.

    Each record:
        {
            "pmid":               str,
            "title":              str,
            "source":             "Whitelist" | "DVD" | "LitVar2" |
                                  "PubMed" | "PMC_fulltext",
            "abstract":           str,
            "methods":            str,
            "results":            str,
            "variant_contexts":   [str, ...],   # ±800 chars around mentions
            "has_full_text":      bool,
        }

    Merges 5 sources in priority order; deduplicates by PMID.
    Priority: Whitelist (curator-selected canonical) → DVD (per-variant
    curator-selected) → LitVar2 (NCBI variant-indexed, catches
    supplementary-table mentions) → PubMed (gene+variant multi-query) →
    PMC full-text (variant in body text).
    """
    variant_1 = None   # lazy

    # ── Source 0: Gene-specific functional whitelist (HIGHEST priority) ──
    whitelist_pmids = get_whitelist_pmids(gene)
    if verbose:
        print(f"    Whitelist PMIDs: {len(whitelist_pmids)}")

    # ── Source 1: DVD-curated ──
    dvd_pmids_raw = lookup_dvd_pmids(gene, protein_change)
    # Drop meta/reference papers that are not variant-functional
    dvd_pmids = [p for p in dvd_pmids_raw if not is_meta_reference(p)]
    if verbose:
        n_dropped = len(dvd_pmids_raw) - len(dvd_pmids)
        print(f"    DVD PMIDs: {len(dvd_pmids)} "
              f"(dropped {n_dropped} meta-reference)")

    # ── Source 2: LitVar2 (NCBI variant-indexed; reaches supp tables) ──
    try:
        litvar_hits = search_litvar2(gene, protein_change,
                                     max_results=max_pmids,
                                     maxdate=maxdate)
        litvar_pmids = litvar_hits.get("pmids", [])
        if verbose:
            print(f"    LitVar2 PMIDs: {len(litvar_pmids)}"
                  f"{' (pubdate≤' + maxdate + ')' if maxdate else ''}")
    except Exception as e:
        if verbose:
            print(f"    LitVar2 failed: {e}")
        litvar_pmids = []

    # ── Source 3: PubMed multi-query (with pubdate filter if maxdate given) ──
    pubmed_hits = search_pubmed_multi(gene, protein_change,
                                      disease_context=disease_context,
                                      max_results=max_pmids,
                                      maxdate=maxdate)
    pubmed_pmids = pubmed_hits.get("pmids", [])
    if verbose:
        print(f"    PubMed multi-query PMIDs: {len(pubmed_pmids)}"
              f"{' (pubdate≤' + maxdate + ')' if maxdate else ''}")

    # ── Source 4: PMC full-text ──
    try:
        pmc_hits = search_pmc_fulltext(gene, protein_change,
                                       max_results=max_pmids, maxdate=maxdate)
        pmc_pmids = pmc_hits.get("pmids", [])
        if verbose:
            print(f"    PMC full-text PMIDs: {len(pmc_pmids)}")
    except Exception as e:
        if verbose:
            print(f"    PMC full-text failed: {e}")
        pmc_pmids = []

    # ── DVD PMID pubdate filter (if maxdate given) ──
    # DVD curators may have added post-cutoff PMIDs that cite the
    # ClinVar label itself — temporal leakage. Filter by fetching each
    # PMID's publication year via fetch_pubmed_abstract and dropping
    # post-cutoff ones.
    if maxdate is not None and dvd_pmids:
        cutoff_year = int(str(maxdate).split("/")[0])
        kept_dvd = []
        for pmid in dvd_pmids:
            try:
                meta = fetch_pubmed_abstract(pmid)
                yr = meta.get("year")
                if yr is None or int(yr) < cutoff_year:
                    kept_dvd.append(pmid)
            except Exception:
                # If we cannot determine year, keep the PMID (conservative)
                kept_dvd.append(pmid)
        if verbose and len(kept_dvd) != len(dvd_pmids):
            print(f"    DVD PMID pubdate filter: kept {len(kept_dvd)} / "
                  f"dropped {len(dvd_pmids) - len(kept_dvd)} post-{cutoff_year}")
        dvd_pmids = kept_dvd

    # Merge PMIDs preserving priority:
    # whitelist → DVD → LitVar2 → PubMed → PMC
    # (curator-selected first, then variant-indexed, then gene-indexed).
    ordered_pmids: list[str] = []
    for p in whitelist_pmids:
        if p not in ordered_pmids:
            ordered_pmids.append(p)
    for p in dvd_pmids:
        if p not in ordered_pmids:
            ordered_pmids.append(p)
    for p in litvar_pmids:
        if p not in ordered_pmids and not is_meta_reference(p):
            ordered_pmids.append(p)
    for p in pubmed_pmids:
        if p not in ordered_pmids and not is_meta_reference(p):
            ordered_pmids.append(p)
    for p in pmc_pmids:
        if p not in ordered_pmids and not is_meta_reference(p):
            ordered_pmids.append(p)

    # Tag each PMID with its source (priority order of the first hit).
    def source_of(p: str) -> str:
        if p in whitelist_pmids:
            return "Whitelist"
        if p in dvd_pmids:
            return "DVD"
        if p in litvar_pmids:
            return "LitVar2"
        if p in pmc_pmids and p not in pubmed_pmids:
            return "PMC_fulltext"
        return "PubMed"

    records = []
    for pmid in ordered_pmids[:max_pmids]:
        abs_data = fetch_pubmed_abstract(pmid)
        methods_data = fetch_pubmed_methods(pmid)

        full_text = methods_data.get("full_text_full") or methods_data.get("full_text_snippet", "")
        contexts = extract_variant_context(full_text, gene, protein_change)

        whitelist_desc = describe_whitelist_paper(pmid)
        rec = {
            "pmid": pmid,
            "title": abs_data.get("title", ""),
            "source": source_of(pmid),
            "abstract": abs_data.get("abstract", "")[:2000],
            "methods": methods_data.get("methods", "")[:2000],
            "results": methods_data.get("results", "")[:2500],
            "variant_contexts": contexts,
            "has_full_text": methods_data.get("has_full_text", False),
            "whitelist_description": whitelist_desc,
        }
        records.append(rec)
        if verbose:
            print(f"    {pmid} [{rec['source']}] "
                  f"{'✓' if rec['variant_contexts'] else ' '} "
                  f"{rec['title'][:60]}...")

    return records


def format_for_llm(records: list[dict]) -> list[dict]:
    """Convert internal records to the format expected by brnich.evaluate_brnich.

    Ordering priority: variant-specific context FIRST (critical for
    Moderate/Strong assignment), then whitelist marker, then Results
    (numerical evidence — OR, p-values, %LoF), then Abstract, then
    Methods (protocol). Results is prioritised above Abstract because
    Brnich strength assignment hinges on quantitative outcomes rather
    than on the paper's framing in the abstract.

    Per-paper content budget: 4000 chars (cost-trim 2026-04-28; was
    6000). Variant context is never truncated; the other sections split
    the remaining budget. Halving the budget cuts input tokens ~33 %
    without removing the variant-specific passages that drive Brnich
    Moderate/Strong assignment.
    """
    PER_PAPER_BUDGET = 4000

    lit = []
    for r in records:
        parts: list[str] = []

        # ── 1. Variant-specific context goes FIRST and is never truncated ──
        if r.get("variant_contexts"):
            ctxs = "\n--\n".join(r["variant_contexts"])
            parts.append(
                f"*** VARIANT-SPECIFIC CONTEXT (from full text; "
                f"±800 chars around each mention of the variant) ***\n{ctxs}"
            )

        # ── 2. Whitelist marker (short, kept fully) ──
        if r.get("whitelist_description"):
            parts.append(
                f"NOTE: This paper is a curated HL-specific functional study "
                f"for this gene — {r['whitelist_description']}. Even if the "
                f"specific variant is not in the extracted text, the paper may "
                f"have tested it in its validated assay."
            )

        # ── 3. Results + Abstract + Methods: fill remaining budget ──
        used = sum(len(p) for p in parts) + 2 * len(parts)  # include joiner
        remaining = max(900, PER_PAPER_BUDGET - used)
        abstract = r.get("abstract", "") or ""
        methods = r.get("methods", "") or ""
        results = r.get("results", "") or ""
        # Allocate: Results 40%, Abstract 30%, Methods 30% of remaining.
        # Results weighted highest because Brnich Moderate/Strong gates
        # on quantitative outcomes that typically live in Results.
        res_budget = int(remaining * 0.40)
        abs_budget = int(remaining * 0.30)
        met_budget = remaining - res_budget - abs_budget
        if results:
            parts.append(f"Results: {results[:res_budget]}")
        if abstract:
            parts.append(f"Abstract: {abstract[:abs_budget]}")
        if methods:
            parts.append(f"Methods: {methods[:met_budget]}")

        content = "\n\n".join(parts) if parts else "(no content extracted)"

        lit.append({
            "pmid": r["pmid"],
            "title": r["title"],
            "source": r["source"],
            "content": content,
        })
    return lit
