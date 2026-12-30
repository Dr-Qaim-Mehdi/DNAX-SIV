"""What each component contributes: switch components off one at a time (nonce repeated on purpose)."""
from common import *
from dnax import cipher, metrics as M
V = {"Full DNAX-SIV": {}, "No DNA layer (pad only)": dict(use_dna=False), "No permutation": dict(use_perm=False), "No synthetic IV (nonce only)": dict(use_siv=False)}
rows = []; ims = kodak(); names = [n for n in ims if ims[n].shape == (512, 768)]
for v, kw in V.items():
    for a, b in zip(names, names[1:] + names[:1]):
        p, q = ims[a], ims[b]; c, d = cipher.encrypt(KEY, p, NONCE, **kw)[1], cipher.encrypt(KEY, q, NONCE, **kw)[1]
        p2 = p.copy(); p2[100, 100] ^= 1; n, u = M.npcr_uaci(c, cipher.encrypt(KEY, p2, NONCE, **kw)[1]); h = M.corr(c)
        x = c ^ d; rows.append(dict(variant=v, image=a, entropy=M.entropy(c), chi2_ok=int(M.chi_square(c) < M.CHI2_CRIT), max_abs_corr=max(map(abs, h)), npcr=n, uaci=u, reuse_entropy=M.entropy(x), reuse_equal=float((x == 0).mean())))
save("ablation.csv", rows)
