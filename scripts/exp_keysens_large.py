"""Pre-specified large-sample check of NPCR/UACI: 6000 one-bit key flips and 6000 one-pixel changes, fresh nonce each."""
from common import *
from dnax import cipher, metrics as M
import numba; numba.set_num_threads(2)
rng = np.random.default_rng(99); im = kodak()["kodim11"][:512, :512]; crit = M.critical(im.size); out = {}
for kind in ("key", "pixel"):
    N, U = [], []
    for _ in range(6000):
        n = rng.bytes(12); k = bytearray(KEY); x = im
        if kind == "key": b = int(rng.integers(256)); k[b >> 3] ^= 1 << (b & 7)
        else: x = im.copy(); x[rng.integers(512), rng.integers(512)] ^= 1 << rng.integers(8)
        a, b2 = cipher.encrypt(KEY, im, n)[1], cipher.encrypt(bytes(k), x, n)[1]; p, q = M.npcr_uaci(a, b2); N.append(p); U.append(q)
    N, U = np.array(N), np.array(U); z = lambda v, mu: float((v.mean() - mu) / (v.std(ddof=1) / len(v) ** .5))
    out[kind] = dict(trials=len(N), npcr=N.mean(), npcr_z=z(N, 100 * 255 / 256), npcr_ok=float((N > crit[0]).mean()), uaci=U.mean(), uaci_z=z(U, 100 * 257 / 768), uaci_ok=float(((U > crit[1]) & (U < crit[2])).mean()))
dump("large_sample.json", out); print(json.dumps(out))
