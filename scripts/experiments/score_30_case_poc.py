"""Score the 30-case mechanism + severity LLM cross-validation POC."""
import json
from collections import Counter

results = json.loads(open('/tmp/poc_30_results.json').read())

print(f"Total cases: {len(results)}")
print()

# Mechanism agreement
mech_counts = Counter(r['mech_agree'] for r in results)
print("Mechanism PLM-LLM agreement:")
for k, v in mech_counts.most_common():
    print(f"  {k}: {v} ({100*v/len(results):.0f}%)")

# Severity agreement
sev_counts = Counter(r['severity_agree'] for r in results)
print("\nSeverity PLM-LLM agreement:")
for k, v in sev_counts.most_common():
    print(f"  {k}: {v} ({100*v/len(results):.0f}%)")

# Evidence strength
es_counts = Counter(r['evidence_strength'] for r in results)
print("\nLLM evidence strength:")
for k, v in es_counts.most_common():
    print(f"  {k}: {v} ({100*v/len(results):.0f}%)")

# PLM error catches
plm_caught = sum(1 for r in results if r.get('plm_caught_error'))
plm_partial = sum(1 for r in results if r.get('plm_caught_partial'))
plm_dbgain_off = sum(1 for r in results if r.get('plm_dbgain_off'))
plm_partial_match = sum(1 for r in results if r.get('plm_partial_match'))
print(f"\nPLM mechanism errors caught by LLM: {plm_caught} ({100*plm_caught/len(results):.0f}%)")
print(f"PLM mechanism partially correct (LLM refines): {plm_partial}")
print(f"PLM dB-gain off-target (LLM literature catches): {plm_dbgain_off}")
print(f"PLM partial match (LLM catches subtleties): {plm_partial_match}")

# Per-mechanism class breakdown
by_mech = {}
for r in results:
    mech = r['plm_mech']
    by_mech.setdefault(mech, []).append(r)
print("\nPer PLM-mechanism class:")
for mech, recs in by_mech.items():
    n = len(recs)
    agree = sum(1 for r in recs if r['mech_agree'] == 'yes')
    partial = sum(1 for r in recs if r['mech_agree'] == 'partial')
    disagree = sum(1 for r in recs if r['mech_agree'] == 'no')
    print(f"  {mech} (n={n}): yes={agree} partial={partial} no={disagree}")

# Disagreement detail (where LLM is right per literature)
print("\nLLM-confirmed PLM errors:")
for r in results:
    if r.get('plm_caught_error') or r.get('plm_dbgain_off'):
        flags = []
        if r.get('plm_caught_error'): flags.append('mech-err')
        if r.get('plm_dbgain_off'): flags.append('dB-gain-off')
        print(f"  Case {r['id']}: {r['gene']} {r['pc']} [{', '.join(flags)}]")
        print(f"    PLM: {r['plm_mech']} ({r['plm_mech_score']:.2f}), dB={r['plm_dbgain']:+.2f}")
        print(f"    LLM: {r['llm_mech']} | severity {r['llm_severity']}")
        print(f"      basis: {r['llm_mech_basis'][:100]}")
