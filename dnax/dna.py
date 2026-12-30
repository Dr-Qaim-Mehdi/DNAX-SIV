"""DNA coding rules and base-wise operations. A base is stored as its code under rule 1: A=0,C=1,G=2,T=3."""
import itertools
import numpy as np

# Watson-Crick rules: RULES[i][x] = base assigned to the 2-bit value x, with complement(x)=x^3 <-> complement(base)=3-base
RULES = np.array([p for p in itertools.permutations(range(4)) if all(p[x ^ 3] == 3 - p[x] for x in range(4))], np.uint8)
assert RULES.shape == (8, 4)
INV = np.argsort(RULES, axis=1).astype(np.uint8)

def bytewise(t):
    """Extend 4-entry maps (n,4) to byte maps (n,256) acting on the four bases of a pixel."""
    v = np.arange(256)
    return sum(t[:, (v >> s) & 3].astype(np.uint16) << s for s in (0, 2, 4, 6)).astype(np.uint8)

ENC8 = bytewise(RULES)   # pixel -> strand of four bases
DEC8 = bytewise(INV)     # strand -> pixel

def base_add(a, b):
    """Mod-4 addition carried out independently on the four bases of each byte."""
    return ((a & 0x33) + (b & 0x33) & 0x33) | (((a >> 2) & 0x33) + ((b >> 2) & 0x33) & 0x33) << 2
