"""Quick test: does LLM differentiate KCNQ4 variants when given raw biochemistry?

Usage: python analysis/mave_kcnq4/biochem_test.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from step3_llm.agent.llm_client import LLMClient


# Amino acid properties — all 20 standard AAs
AA_PROPS = {
    'A': {'name':'Ala', 'charge':0,  'polar':False, 'hydrophobic':True,  'size':'small',  'class':'aliphatic'},
    'R': {'name':'Arg', 'charge':+1, 'polar':True,  'hydrophobic':False, 'size':'large',  'class':'basic'},
    'N': {'name':'Asn', 'charge':0,  'polar':True,  'hydrophobic':False, 'size':'medium', 'class':'amide'},
    'D': {'name':'Asp', 'charge':-1, 'polar':True,  'hydrophobic':False, 'size':'medium', 'class':'acidic'},
    'C': {'name':'Cys', 'charge':0,  'polar':True,  'hydrophobic':False, 'size':'small',  'class':'sulfur'},
    'E': {'name':'Glu', 'charge':-1, 'polar':True,  'hydrophobic':False, 'size':'medium', 'class':'acidic'},
    'Q': {'name':'Gln', 'charge':0,  'polar':True,  'hydrophobic':False, 'size':'medium', 'class':'amide'},
    'G': {'name':'Gly', 'charge':0,  'polar':False, 'hydrophobic':False, 'size':'tiny',   'class':'special'},
    'H': {'name':'His', 'charge':+0.1,'polar':True,  'hydrophobic':False, 'size':'medium', 'class':'basic'},
    'I': {'name':'Ile', 'charge':0,  'polar':False, 'hydrophobic':True,  'size':'medium', 'class':'aliphatic'},
    'L': {'name':'Leu', 'charge':0,  'polar':False, 'hydrophobic':True,  'size':'medium', 'class':'aliphatic'},
    'K': {'name':'Lys', 'charge':+1, 'polar':True,  'hydrophobic':False, 'size':'large',  'class':'basic'},
    'M': {'name':'Met', 'charge':0,  'polar':False, 'hydrophobic':True,  'size':'medium', 'class':'sulfur'},
    'F': {'name':'Phe', 'charge':0,  'polar':False, 'hydrophobic':True,  'size':'large',  'class':'aromatic'},
    'P': {'name':'Pro', 'charge':0,  'polar':False, 'hydrophobic':True,  'size':'medium', 'class':'special'},
    'S': {'name':'Ser', 'charge':0,  'polar':True,  'hydrophobic':False, 'size':'small',  'class':'hydroxyl'},
    'T': {'name':'Thr', 'charge':0,  'polar':True,  'hydrophobic':False, 'size':'small',  'class':'hydroxyl'},
    'W': {'name':'Trp', 'charge':0,  'polar':False, 'hydrophobic':True,  'size':'large',  'class':'aromatic'},
    'Y': {'name':'Tyr', 'charge':0,  'polar':True,  'hydrophobic':False, 'size':'large',  'class':'aromatic'},
    'V': {'name':'Val', 'charge':0,  'polar':False, 'hydrophobic':True,  'size':'medium', 'class':'aliphatic'},
}

# BLOSUM62 partial — diagonal off
BLOSUM62 = {
    ('D','V'): -3, ('D','N'): 1,  ('D','H'): -1, ('D','Y'): -3, ('D','A'): -2,
    ('D','G'): -1, ('D','E'): 2,  ('D','C'): -3, ('D','F'): -3, ('D','I'): -3,
    ('D','K'): -1, ('D','L'): -4, ('D','M'): -3, ('D','P'): -1, ('D','Q'): 0,
    ('D','R'): -2, ('D','S'): 0,  ('D','T'): -1, ('D','W'): -4,
    ('M','V'): 1,  ('M','I'): 1,  ('M','L'): 2,  ('M','A'): -1, ('M','T'): -1,
}


PROT_3TO1 = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Gln':'Q','Glu':'E',
             'Gly':'G','His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F',
             'Pro':'P','Ser':'S','Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}


def parse_pc(pc: str):
    """Asp695Val → ('D', 695, 'V')"""
    import re
    m = re.match(r'([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})', pc)
    if not m: return None
    return PROT_3TO1[m.group(1)], int(m.group(2)), PROT_3TO1[m.group(3)]


def chemistry_change_desc(wt: str, mut: str) -> str:
    w, m = AA_PROPS[wt], AA_PROPS[mut]
    notes = []
    if w['charge'] != m['charge']:
        notes.append(f"CHARGE change ({w['charge']} → {m['charge']})")
    if w['polar'] != m['polar']:
        notes.append(f"polarity flip ({'polar' if w['polar'] else 'nonpolar'} → {'polar' if m['polar'] else 'nonpolar'})")
    if w['hydrophobic'] != m['hydrophobic']:
        notes.append(f"hydrophobicity flip")
    if w['class'] != m['class']:
        notes.append(f"class shift ({w['class']} → {m['class']})")
    if w['size'] != m['size']:
        notes.append(f"size shift ({w['size']} → {m['size']})")
    return "; ".join(notes) if notes else "minimal chemistry change (very conservative)"


def get_sequence_context(seq: str, pos: int, half: int = 10) -> str:
    """Return ±half residue window around pos."""
    if not seq or pos < 1 or pos > len(seq):
        return "N/A"
    s, e = max(0, pos-1-half), min(len(seq), pos+half)
    window = seq[s:e]
    rel = pos-1 - s
    return f"{window[:rel]}[{window[rel]}]{window[rel+1:]}  (±{half} aa, brackets mark pos {pos})"


def biochem_prompt(row, seq: str) -> tuple[str, str]:
    pc = row['protein_change']
    wt, pos, mut = parse_pc(pc)
    chem = chemistry_change_desc(wt, mut)
    blosum = BLOSUM62.get((wt, mut), 'N/A')
    seq_ctx = get_sequence_context(seq, pos, half=10)

    system = """You are a protein biochemist evaluating a hearing-loss missense variant.

Use chemistry, structure, sequence context, and predictor signals to predict
the variant's functional impact (probability the variant is pathogenic).

OUTPUT STRICT JSON:
{
  "p_pathogenic": <float 0.00–1.00, TWO decimal places, FINE-GRAINED>,
  "biochem_reasoning": "<2-3 sentences: how chemistry change disrupts function>",
  "key_signals": ["<top 2-3 signals driving the call>"]
}

CRITICAL: DIFFERENTIATE based on chemistry. Variants at the same residue with
different mutant amino acids MUST get different scores. e.g., D→V (charge loss
+ hydrophobic swap) should score MEANINGFULLY DIFFERENT from D→E (conservative
acid swap).

AVOID round numbers (0.50, 0.55, 0.60). Use specific values like 0.42, 0.73, 0.81."""

    user = f"""Gene: KCNQ4 (Kv7.4 voltage-gated K+ channel, autosomal dominant DFNA2A)

Variant: p.{pc}  (residue {pos})

Amino acid chemistry:
  WT  ({wt}, {AA_PROPS[wt]['name']}): charge={AA_PROPS[wt]['charge']}, {'polar' if AA_PROPS[wt]['polar'] else 'nonpolar'}, {'hydrophobic' if AA_PROPS[wt]['hydrophobic'] else 'hydrophilic'}, size={AA_PROPS[wt]['size']}, class={AA_PROPS[wt]['class']}
  MUT ({mut}, {AA_PROPS[mut]['name']}): charge={AA_PROPS[mut]['charge']}, {'polar' if AA_PROPS[mut]['polar'] else 'nonpolar'}, {'hydrophobic' if AA_PROPS[mut]['hydrophobic'] else 'hydrophilic'}, size={AA_PROPS[mut]['size']}, class={AA_PROPS[mut]['class']}
  Chemistry change: {chem}
  BLOSUM62 score: {blosum}

Position context (KCNQ4):
  Sequence ±10aa: {seq_ctx}
  Domain location: position {pos} is in KCNQ4 protein (use your knowledge of Kv7.4 domains)

Predictor signals:
  REVEL: {row.get('mv_revel_score_full', row.get('final_revel', 'N/A'))}
  AlphaMissense: {row.get('mv_am_score_full', row.get('final_am_score', 'N/A'))}
  CADD: {row.get('mv_cadd_phred_full', row.get('final_cadd', 'N/A'))}
  ESM1b LLR: {row.get('mv_esm1b_score', 'N/A')}
  EVE: {row.get('mv_eve_score', 'N/A')}
  phyloP: {row.get('mv_phylop_score', 'N/A')}

Population frequency:
  gnomAD AF: {row.get('final_maf', 'absent (not in gnomAD)')}

Task: Predict functional impact (p_pathogenic ∈ [0,1])."""

    return system, user


def main():
    # Load parquet (full *_full predictor columns) + MAVE
    s1 = pd.read_parquet(ROOT/'data/cache/enriched_val_mave_kcnq4_with_clean_predictors.parquet')
    cols = ['gene','protein_change','mv_revel_score_full','mv_cadd_phred_full',
            'mv_am_score_full','mv_eve_score','mv_esm1b_score','mv_phylop_score',
            'final_maf']
    df = s1[cols].copy()
    mave = pd.read_csv(ROOT/'step1_enrich/inputs/hearing_data/splits/val_mave_kcnq4.csv')
    df = df.merge(mave[['gene','protein_change','mave_score']], on=['gene','protein_change'])

    # Same 8 variants as before debug
    targets = ['Asp695Gly','Asp695His','Asp695Val','Asp695Asn','Asp695Tyr',
               'Asp695Ala','Met694Val','Asp695Glu']
    test = df[df.protein_change.isin(targets)].copy()
    print(f"Loaded {len(test)} variants")

    # KCNQ4 sequence
    seqs = pd.read_csv('/Users/pipi/Projects/QAFI_Paper/hearing/data/features/gene_sequences.csv').set_index('gene')
    kcnq4_seq = seqs.loc['KCNQ4', 'sequence']

    llm = LLMClient()
    print(f"\n{'Variant':<14} {'mave':>7}  {'p_path':>8}  Reasoning (truncated)")
    print('-' * 100)
    results = []
    for _, r in test.iterrows():
        sys_p, usr_p = biochem_prompt(r.to_dict(), kcnq4_seq)
        try:
            out = llm.call_json(system=sys_p, user=usr_p, max_tokens=600, temperature=0.3)
        except Exception as e:
            out = {'error': f'{type(e).__name__}: {e}'}
        p_path = out.get('p_pathogenic', 'ERR')
        reason = out.get('biochem_reasoning', out.get('error',''))[:80]
        print(f"{r.protein_change:<14} {r.mave_score:>7.3f}  {str(p_path):>8}  {reason}")
        results.append({'pc': r.protein_change, 'mave': r.mave_score,
                        'p_path': p_path, 'reasoning': out.get('biochem_reasoning',''),
                        'signals': out.get('key_signals',[])})

    # Compute spearman if all numeric
    try:
        from scipy.stats import spearmanr
        nums = [(r['mave'], r['p_path']) for r in results if isinstance(r['p_path'], (int, float))]
        if len(nums) >= 5:
            mave_vals = [x[0] for x in nums]; p_vals = [x[1] for x in nums]
            rho, p = spearmanr(mave_vals, p_vals)
            print(f"\nSpearman ρ(p_path, mave) = {rho:.3f}  p={p:.3f}  n={len(nums)}")
            print("(Expect NEGATIVE ρ: higher p_pathogenic = lower mave functional score)")
    except Exception as e:
        print(f"\nSpearman calc failed: {e}")

    print("\nUnique p_path values:", set(r['p_path'] for r in results))


if __name__ == "__main__":
    main()
