"""Validates dnax/nist.py against the reference P-values of NIST SP 800-22 Rev. 1a:
the worked examples of Section 2 (short sequences) and Appendix B (first 10^6 binary digits of e).
Writes results/nist_validation.csv."""
from common import *
from dnax import nist

E100 = "1100100100001111110110101010001000100001011010001100001000110100110001001100011001100010100010111000"
b = lambda s: np.array([int(c) for c in s], np.uint8)
rows = [dict(source="Sec. 2 example (n = 100)", test=t, reference=r, ours=f()) for t, r, f in (
    ("Frequency", 0.109599, lambda: nist.frequency(b(E100))),
    ("BlockFrequency (M = 10)", 0.706438, lambda: nist.block_frequency(b(E100), 10)),
    ("Runs", 0.500798, lambda: nist.runs(b(E100))))]
res = nist.run_all(nist.e_bits())
for t, refs in nist.E_REFERENCE.items():
    for i, r in refs:
        rows.append(dict(source="Appendix B, e (n = 10^6)", test=t + (f" [{i}]" if len(refs) > 1 or i else ""), reference=r, ours=res[t][i]))
for r in rows: r["abs_diff"] = abs(r["ours"] - r["reference"]); r["agree_5dp"] = r["abs_diff"] < 2e-6
save("nist_validation.csv", rows)
for r in rows: print(f'{r["source"][:12]:12s} {r["test"]:28s} ref {r["reference"]:.6f} ours {r["ours"]:.6f} {"ok" if r["agree_5dp"] else "DIFF"}')
