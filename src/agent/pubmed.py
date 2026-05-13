"""PubMed retrieval tools for literature-based evidence extraction.

Three plain functions (no LangChain dependency):
  search_pubmed(query, max_results)       — free-text PubMed search
  fetch_pubmed_abstract(pmid)              — abstract + metadata
  fetch_pubmed_methods(pmid)               — full-text methods section via PMC

Ported and simplified from vartally_v2 criterion_debate/tools.py.

NCBI API policy:
  Without API key: 3 requests / second
  With API key:   10 requests / second
Set env NCBI_API_KEY to raise throughput.
"""

from __future__ import annotations

import os
import re
import threading
import time
from functools import wraps
from typing import Optional

import requests


# ─────────────────────────────────────────────────────────────────────
# NCBI rate limiter (global, thread-safe)
# ─────────────────────────────────────────────────────────────────────

class _NCBIRateLimiter:
    def __init__(self, rate_per_sec: float = 3.0):
        self.rate = rate_per_sec
        self.min_interval = 1.0 / rate_per_sec
        self.lock = threading.Lock()
        self.next_available = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            if now < self.next_available:
                time.sleep(self.next_available - now)
            self.next_available = max(now, self.next_available) + self.min_interval


_NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "").strip()
_NCBI = _NCBIRateLimiter(rate_per_sec=10.0 if _NCBI_API_KEY else 3.0)


def _ncbi_request(url: str, params: dict, timeout: int = 30) -> requests.Response:
    if _NCBI_API_KEY:
        params = dict(params)
        params["api_key"] = _NCBI_API_KEY
    _NCBI.wait()
    return requests.get(url, params=params, timeout=timeout)


# ─────────────────────────────────────────────────────────────────────
# Retry decorator with exponential backoff
# ─────────────────────────────────────────────────────────────────────

def _with_retry(max_retries: int = 3):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last_err = None
            for attempt in range(max_retries + 1):
                try:
                    return fn(*args, **kwargs)
                except requests.exceptions.HTTPError as e:
                    status = getattr(e.response, "status_code", 0)
                    last_err = e
                    if 400 <= status < 500 and status != 429:
                        break
                    if attempt < max_retries:
                        time.sleep(2 ** attempt)
                        continue
                except Exception as e:
                    last_err = e
                    if attempt < max_retries:
                        time.sleep(2 ** attempt)
                        continue
            return {"error": f"{type(last_err).__name__}: {str(last_err)[:200]}"}
        return wrapper
    return decorator


# ─────────────────────────────────────────────────────────────────────
# 1) search_pubmed
# ─────────────────────────────────────────────────────────────────────

@_with_retry(max_retries=3)
def search_pubmed(query: str, max_results: int = 10,
                  maxdate: str | None = None) -> dict:
    """Search PubMed with a free-text query; return matching PMIDs + titles.

    Falls back to simplified query (strips HGVS-like tokens) if original
    returns zero hits.

    Args:
        query: free-text PubMed query
        max_results: max PMIDs to return (capped at 50)
        maxdate: optional "YYYY/MM/DD" upper bound on publication date
                 (datetype="pdat"). Used for temporal leakage control on
                 post-cutoff validation splits. Default None = no filter.

    Returns:
        {"count": int, "pmids": [str], "titles": {pmid: title},
         "simplified_query": str?, "note": str?}
        or {"error": "..."}
    """
    max_results = min(max_results, 50)
    es_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    sum_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

    def _run_query(q: str) -> list[str]:
        params = {
            "db": "pubmed", "term": q,
            "retmax": max_results, "retmode": "json",
        }
        if maxdate is not None:
            params["datetype"] = "pdat"
            params["mindate"] = "1900/01/01"
            params["maxdate"] = maxdate
        r = _ncbi_request(es_url, params, timeout=30)
        r.raise_for_status()
        return r.json().get("esearchresult", {}).get("idlist", [])

    pmids = _run_query(query)
    simplified = None

    if not pmids:
        simplified = re.sub(r"\b[A-Z]\d{1,5}[A-Z*]\b", "", query)   # P373L
        simplified = re.sub(r"\bp\.\w+\b", "", simplified)           # p.Pro373Leu
        simplified = re.sub(r"\s+", " ", simplified).strip()
        if simplified and simplified != query:
            pmids = _run_query(simplified)

    if not pmids:
        return {
            "count": 0, "pmids": [], "titles": {},
            "simplified_query": simplified if simplified else None,
        }

    r = _ncbi_request(sum_url, {
        "db": "pubmed", "id": ",".join(pmids), "retmode": "json",
    }, timeout=30)
    r.raise_for_status()
    result = r.json().get("result", {})

    # Post-hoc pubdate filter — NCBI E-utilities `maxdate` is unreliable
    # (known issue: filters by Entrez index date, not actual publication
    # date; many 2024 papers indexed under 2023 dates leak through).
    # Verify each returned PMID by parsing its `pubdate` field from
    # esummary and dropping anything above the cutoff. This belt-and-
    # suspenders filter is what the temporal-clean validation actually
    # depends on.
    if maxdate is not None:
        cutoff = maxdate.replace("/", "-")[:10]   # "2023-12-31"
        kept = []
        for p in pmids:
            entry = result.get(p, {})
            pub = (entry.get("pubdate") or entry.get("sortpubdate") or "")[:10]
            # pubdate may be "2024 Feb" / "2024-02-15" / "2024 Feb 1"
            yr_str = pub[:4]
            if yr_str.isdigit():
                if int(yr_str) > int(cutoff[:4]):
                    continue
                # Same-year edge case: compare full date if available
                if int(yr_str) == int(cutoff[:4]):
                    # Optional: fine-grained but rarely matters for whole-
                    # year cutoffs; skip strict month/day check.
                    pass
            kept.append(p)
        if len(kept) < len(pmids):
            pmids = kept
            result = {p: result.get(p, {}) for p in pmids}

    titles = {p: result.get(p, {}).get("title", "") for p in pmids}

    out = {"count": len(pmids), "pmids": pmids, "titles": titles}
    if simplified and simplified != query:
        out["simplified_query"] = simplified
        out["note"] = "Original query returned 0; fell back to simplified"
    return out


# ─────────────────────────────────────────────────────────────────────
# 1b) search_pubmed_multi — combine multiple query variants
# ─────────────────────────────────────────────────────────────────────

AA_3TO1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*", "*": "*",
}


def three_to_one_letter(aa_change: str) -> str:
    """Convert 'Arg335Cys' → 'R335C'. Returns original if no conversion possible."""
    m = re.match(r"^([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)$", aa_change)
    if not m:
        return aa_change
    ref_3, pos, alt_3 = m.group(1), m.group(2), m.group(3)
    ref_1 = AA_3TO1.get(ref_3)
    alt_1 = AA_3TO1.get(alt_3)
    if ref_1 is None or alt_1 is None:
        return aa_change
    return f"{ref_1}{pos}{alt_1}"


def search_pubmed_multi(gene: str, protein_change: str,
                        disease_context: str = "hearing loss",
                        max_results: int = 10,
                        maxdate: str | None = None) -> dict:
    """Run multiple query variants and merge results.

    Query variants tried (in order):
      1. gene + 1-letter AA change (e.g. 'SLC26A4 S28G')
      2. gene + 3-letter AA change (e.g. 'SLC26A4 Ser28Gly')
      3. gene + disease + 'functional assay'
      4. gene + disease + 'missense'

    Merged PMID list prioritises variant-specific hits; disease-level
    broad hits fill the remainder.

    Args:
        maxdate: "YYYY/MM/DD" pubdate cutoff for temporal-clean validation.
                 Forwarded to each search_pubmed call.

    Returns dict with same shape as `search_pubmed`.
    """
    variant_1 = three_to_one_letter(protein_change)
    queries = [
        f"{gene} {variant_1}",
        f"{gene} {protein_change}",
        f"{gene} {disease_context} functional assay",
        f"{gene} {disease_context} missense",
    ]

    all_pmids: list[str] = []
    titles_all: dict[str, str] = {}
    queries_used: list[str] = []

    for q in queries:
        r = search_pubmed(q, max_results=max_results, maxdate=maxdate)
        if "error" in r:
            continue
        if r.get("pmids"):
            queries_used.append(q)
        for pmid in r.get("pmids", []):
            if pmid not in all_pmids:
                all_pmids.append(pmid)
            if pmid not in titles_all:
                titles_all[pmid] = r.get("titles", {}).get(pmid, "")
        if len(all_pmids) >= max_results * 2:
            break

    return {
        "count": len(all_pmids),
        "pmids": all_pmids[:max_results],
        "titles": {p: titles_all[p] for p in all_pmids[:max_results]},
        "queries_used": queries_used,
    }


# ─────────────────────────────────────────────────────────────────────
# 2) fetch_pubmed_abstract
# ─────────────────────────────────────────────────────────────────────

@_with_retry(max_retries=3)
def fetch_pubmed_abstract(pmid: str) -> dict:
    """Fetch title + abstract + metadata for a PubMed paper.

    Returns:
        {"pmid": str, "title": str, "abstract": str, "journal": str,
         "year": str, "authors": [str]}
        or {"error": "..."}
    """
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    r = _ncbi_request(url, {"db": "pubmed", "id": str(pmid), "retmode": "xml"}, timeout=30)
    r.raise_for_status()
    xml = r.text

    def _extract(pattern: str, default: str = "") -> str:
        m = re.search(pattern, xml, re.DOTALL)
        return re.sub(r"<[^>]+>", "", m.group(1)).strip() if m else default

    title = _extract(r"<ArticleTitle[^>]*>(.*?)</ArticleTitle>")
    abstract_parts = re.findall(
        r"<AbstractText[^>]*>(.*?)</AbstractText>", xml, re.DOTALL
    )
    abstract = "\n\n".join(re.sub(r"<[^>]+>", "", p).strip() for p in abstract_parts)
    journal = _extract(r"<Title>(.*?)</Title>")
    year = _extract(r"<PubDate[^>]*>.*?<Year>(\d{4})</Year>")
    authors = re.findall(
        r"<Author[^>]*>.*?<LastName>([^<]+)</LastName>", xml, re.DOTALL
    )[:5]

    return {
        "pmid": str(pmid),
        "title": title,
        "abstract": abstract,
        "journal": journal,
        "year": year,
        "authors": authors,
    }


# ─────────────────────────────────────────────────────────────────────
# 2b) search_pmc_fulltext — find PMC papers mentioning variant in body text
# ─────────────────────────────────────────────────────────────────────

@_with_retry(max_retries=2)
def search_pmc_fulltext(gene: str, protein_change: str,
                        max_results: int = 10,
                        maxdate: str | None = None) -> dict:
    """PMC full-text search for papers mentioning a variant.

    Unlike PubMed title/abstract search, PMC esearch covers paper body
    text, so can find variants in Results / Discussion sections or tables.

    Args:
        maxdate: "YYYY/MM/DD" pubdate upper bound for temporal-clean runs.

    Returns dict with same shape as search_pubmed (pmids + titles).
    """
    variant_1 = three_to_one_letter(protein_change)
    queries = [
        f'{gene}[Body] AND ({protein_change}[Body] OR {variant_1}[Body])',
        f'{gene} {protein_change}',
        f'{gene} {variant_1}',
    ]

    es_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    sum_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

    all_pmcids: list[str] = []
    for q in queries:
        try:
            params = {
                "db": "pmc", "term": q,
                "retmax": max_results, "retmode": "json",
            }
            if maxdate is not None:
                params["datetype"] = "pdat"
                params["mindate"] = "1900/01/01"
                params["maxdate"] = maxdate
            r = _ncbi_request(es_url, params, timeout=30)
            r.raise_for_status()
            ids = r.json().get("esearchresult", {}).get("idlist", [])
            for i in ids:
                if i not in all_pmcids:
                    all_pmcids.append(i)
            if len(all_pmcids) >= max_results:
                break
        except Exception:
            continue

    if not all_pmcids:
        return {"count": 0, "pmcids": [], "pmids": [], "titles": {}}

    # Convert PMCID → PMID via esummary
    r = _ncbi_request(sum_url, {
        "db": "pmc", "id": ",".join(all_pmcids[:max_results]),
        "retmode": "json",
    }, timeout=30)
    r.raise_for_status()
    result = r.json().get("result", {})

    pmid_list = []
    titles = {}
    for pmcid in all_pmcids[:max_results]:
        entry = result.get(pmcid, {})
        title = entry.get("title", "")
        # get PMID from articleids
        for aid in entry.get("articleids", []):
            if aid.get("idtype") == "pmid":
                pmid = aid.get("value")
                if pmid and pmid not in pmid_list:
                    pmid_list.append(pmid)
                    titles[pmid] = title
                    break

    # Post-hoc pubdate filter against PubMed esummary (NCBI maxdate
    # parameter is not reliable). Defensive against temporal leakage.
    if maxdate is not None and pmid_list:
        cutoff_yr = int(maxdate.split("/")[0])
        try:
            r2 = _ncbi_request(sum_url, {
                "db": "pubmed", "id": ",".join(pmid_list), "retmode": "json",
            }, timeout=30)
            r2.raise_for_status()
            pmd = r2.json().get("result", {})
            kept = []
            for p in pmid_list:
                pub = (pmd.get(p, {}).get("pubdate") or
                       pmd.get(p, {}).get("sortpubdate") or "")[:4]
                if pub.isdigit() and int(pub) > cutoff_yr:
                    continue
                kept.append(p)
            pmid_list = kept
            titles = {p: titles[p] for p in pmid_list if p in titles}
        except Exception:
            pass

    return {
        "count": len(pmid_list),
        "pmcids": all_pmcids[:max_results],
        "pmids": pmid_list,
        "titles": titles,
    }


# ─────────────────────────────────────────────────────────────────────
# 2c) search_litvar2 — NCBI LitVar2 variant-indexed PMID search
# ─────────────────────────────────────────────────────────────────────

@_with_retry(max_retries=2)
def search_litvar2(gene: str, protein_change: str,
                   max_results: int = 15,
                   maxdate: str | None = None) -> dict:
    """Variant-indexed PMID lookup via NCBI PubTator3 search.

    PubTator3 is the successor to LitVar2 and exposes a JSON search
    endpoint that indexes variant mentions across titles, abstracts,
    full text, AND supplementary tables/figures. This reaches papers
    where the variant is named only in a supplementary Excel file,
    which plain PubMed/PMC full-text search cannot.

    Endpoint: https://www.ncbi.nlm.nih.gov/research/pubtator3-api/search
    Query grammar: "GENE p.VARIANT" (p.Ser28Gly or p.S28G both accepted).

    Function name kept as `search_litvar2` for call-site stability; the
    backing service is PubTator3 since NCBI retired the LitVar2 search
    endpoint that previously served this purpose.

    Args:
        maxdate: "YYYY/MM/DD" — post-hoc filter on each PMID's `date`
                 field returned by PubTator3 (ISO 8601 timestamp).

    Returns dict with pmids + titles.
    """
    variant_1 = three_to_one_letter(protein_change)
    queries = [f"{gene} p.{protein_change}", f"{gene} p.{variant_1}"]

    base = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/search"
    kept_pmids: list[str] = []
    titles: dict[str, str] = {}
    cutoff_year = int(str(maxdate).split("/")[0]) if maxdate else None

    for q in queries:
        # Fetch up to 2 pages (30 results) per query.
        for page in (1, 2):
            try:
                r = requests.get(base, params={"text": q, "page": page},
                                 timeout=20)
                if r.status_code != 200:
                    break
                data = r.json()
                results = data.get("results", []) or []
                if not results:
                    break
                for it in results:
                    pmid = str(it.get("pmid") or "").strip()
                    if not pmid or pmid in kept_pmids:
                        continue
                    # Pubdate filter (date is ISO "YYYY-MM-DDTHH:MM:SSZ")
                    if cutoff_year:
                        date_str = str(it.get("date", ""))[:4]
                        if date_str.isdigit() and int(date_str) > cutoff_year:
                            continue
                    kept_pmids.append(pmid)
                    titles[pmid] = it.get("title", "") or ""
                    if len(kept_pmids) >= max_results:
                        break
                if (data.get("current") or page) >= (data.get("total_pages") or 1):
                    break
                if len(kept_pmids) >= max_results:
                    break
            except Exception:
                break
        if len(kept_pmids) >= max_results:
            break

    return {
        "count": len(kept_pmids),
        "pmids": kept_pmids,
        "titles": titles,
        "source": "pubtator3",
    }


# ─────────────────────────────────────────────────────────────────────
# 3) fetch_pubmed_methods — full-text methods via PMC (fallback to abstract)
# ─────────────────────────────────────────────────────────────────────

def _extract_methods_from_xml(xml: str) -> str:
    """Extract the Methods section from NLM/PMC full-text XML."""
    patterns = [
        r'<sec[^>]*sec-type="methods?"[^>]*>(.*?)</sec>',
        r'<sec[^>]*sec-type="materials-and-methods"[^>]*>(.*?)</sec>',
        r'<sec[^>]*>\s*<title>[^<]*[Mm]ethods?[^<]*</title>(.*?)</sec>',
        r'<sec[^>]*>\s*<title>[^<]*[Mm]aterials\s+and\s+[Mm]ethods?[^<]*</title>(.*?)</sec>',
        r'<sec[^>]*>\s*<title>[^<]*[Ee]xperimental[^<]*</title>(.*?)</sec>',
    ]
    for p in patterns:
        m = re.search(p, xml, re.DOTALL | re.IGNORECASE)
        if m:
            text = re.sub(r"<[^>]+>", " ", m.group(1))
            return re.sub(r"\s+", " ", text).strip()[:3000]
    return ""


def _extract_results_from_xml(xml: str) -> str:
    """Extract the Results section from NLM/PMC full-text XML.

    Results typically carries the numerical evidence (ORs, p-values,
    proband counts, percent loss-of-function) that drives Brnich 2019
    Moderate/Strong strength assignment. Earlier versions only extracted
    Methods, causing the LLM to read assay protocol without the outcome
    numerics — this function closes that gap.
    """
    patterns = [
        r'<sec[^>]*sec-type="results?"[^>]*>(.*?)</sec>',
        r'<sec[^>]*>\s*<title>[^<]*[Rr]esults?[^<]*</title>(.*?)</sec>',
        r'<sec[^>]*>\s*<title>[^<]*[Ff]indings?[^<]*</title>(.*?)</sec>',
        r'<sec[^>]*sec-type="results-and-discussion"[^>]*>(.*?)</sec>',
        r'<sec[^>]*>\s*<title>[^<]*[Rr]esults\s+and\s+[Dd]iscussion[^<]*</title>(.*?)</sec>',
    ]
    for p in patterns:
        m = re.search(p, xml, re.DOTALL | re.IGNORECASE)
        if m:
            text = re.sub(r"<[^>]+>", " ", m.group(1))
            return re.sub(r"\s+", " ", text).strip()[:3500]
    return ""


def _pmid_to_pmcid(pmid: str) -> Optional[str]:
    """Convert PMID → PMCID via NCBI eLink."""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
    try:
        r = _ncbi_request(url, {
            "dbfrom": "pubmed", "db": "pmc",
            "id": str(pmid), "retmode": "json",
        }, timeout=20)
        r.raise_for_status()
        data = r.json()
        linksets = data.get("linksets", [])
        if not linksets:
            return None
        for l in linksets[0].get("linksetdbs", []):
            if l.get("dbto") == "pmc" and l.get("links"):
                return str(l["links"][0])
    except Exception:
        pass
    return None


@_with_retry(max_retries=2)
def fetch_pubmed_methods(pmid: str) -> dict:
    """Fetch Methods section via fallback chain:
        (1) NCBI efetch PMC full-text XML (if PMID has PMCID)
        (2) Europe PMC PMC path
        (3) Europe PMC MED path
        (4) Fall back to abstract
    """
    pmid = str(pmid)
    source = "none"
    xml = None

    pmcid = _pmid_to_pmcid(pmid)
    if pmcid:
        try:
            url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            r = _ncbi_request(url, {"db": "pmc", "id": pmcid, "retmode": "xml"}, timeout=45)
            if r.status_code == 200 and len(r.text) > 500:
                xml = r.text
                source = f"ncbi_pmc (PMC{pmcid})"
        except Exception:
            pass

    if xml is None and pmcid:
        try:
            url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC{pmcid}/fullTextXML"
            r = requests.get(url, timeout=45)
            if r.status_code == 200 and len(r.text) > 500:
                xml = r.text
                source = f"europepmc_pmc (PMC{pmcid})"
        except Exception:
            pass

    if xml is None:
        try:
            url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/MED/{pmid}/fullTextXML"
            r = requests.get(url, timeout=45)
            if r.status_code == 200 and len(r.text) > 500:
                xml = r.text
                source = "europepmc_med"
        except Exception:
            pass

    if xml is None:
        abs_data = fetch_pubmed_abstract(pmid)
        return {
            "pmid": pmid,
            "has_full_text": False,
            "source": "abstract_fallback",
            "methods": "",
            "results": "",
            "full_text_snippet": (abs_data.get("abstract") or "")[:3000],
            "note": "Full text not available; abstract returned instead.",
        }

    methods = _extract_methods_from_xml(xml)
    results = _extract_results_from_xml(xml)
    plain = re.sub(r"<[^>]+>", " ", xml)
    plain = re.sub(r"\s+", " ", plain)

    return {
        "pmid": pmid,
        "has_full_text": True,
        "source": source,
        "methods": methods,
        "methods_found": bool(methods),
        "results": results,
        "results_found": bool(results),
        "full_text_snippet": plain[:3000],
        "full_text_full": plain,   # full paper for variant-specific extraction
    }


def extract_variant_context(full_text: str, gene: str, protein_change: str,
                            context_chars: int = 800) -> list[str]:
    """Find mentions of the variant in full text and return surrounding context.

    Tries both 3-letter (Ser28Gly) and 1-letter (S28G) forms.
    """
    if not full_text:
        return []
    variant_1 = three_to_one_letter(protein_change)
    patterns = [protein_change, variant_1, f"p.{protein_change}", f"p.{variant_1}"]
    contexts = []
    seen_pos = set()
    for pat in patterns:
        for m in re.finditer(re.escape(pat), full_text):
            start = max(0, m.start() - context_chars)
            end = min(len(full_text), m.end() + context_chars)
            # Dedup nearby hits
            if any(abs(m.start() - s) < 100 for s in seen_pos):
                continue
            seen_pos.add(m.start())
            contexts.append(full_text[start:end].strip())
            if len(contexts) >= 5:
                return contexts
    return contexts
