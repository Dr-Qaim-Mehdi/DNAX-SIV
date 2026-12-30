"""Tamper-rejection test."""
from common import *
from dnax import cipher
rng = np.random.default_rng(7); ims = kodak()
# tamper: every modified message must be rejected, every untouched one accepted
im = ims["kodim05"][:128, :128]; t0, c0 = cipher.encrypt(KEY, im, NONCE, b"meta"); res = {}
def attempt(t, c, n=NONCE, a=b"meta"):
    try: cipher.decrypt(KEY, t, c, n, a); return 0
    except cipher.AuthenticationError: return 1
for kind in ("cipher bit", "tag bit", "nonce bit", "metadata", "pixel swap", "shape", "none"):
    k = 0
    for _ in range(1000):
        t, c, n, a = t0, c0.copy(), NONCE, b"meta"
        if kind == "cipher bit": c[tuple(rng.integers(128, size=2))] ^= 1 << rng.integers(8)
        if kind == "tag bit": z = bytearray(t); z[rng.integers(16)] ^= 1 << rng.integers(8); t = bytes(z)
        if kind == "nonce bit": z = bytearray(n); z[rng.integers(12)] ^= 1 << rng.integers(8); n = bytes(z)
        if kind == "metadata": a = rng.bytes(4)
        if kind == "pixel swap":
            while True:
                p, q = tuple(rng.integers(128, size=2)), tuple(rng.integers(128, size=2))
                if c[p] != c[q]: break
            c[p], c[q] = c[q], c[p]
        if kind == "shape": c = c.reshape(64, 256) if _ % 2 else c.reshape(256, 64)
        k += attempt(t, c, n, a)
    res[kind] = dict(trials=1000, rejected=k)
dump("tamper.json", res)
