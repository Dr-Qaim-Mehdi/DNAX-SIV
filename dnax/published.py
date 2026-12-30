"""Two published DNA image ciphers, re-implemented from their descriptions, and a generic base-level attack.

SQ15  C. Song, Y. Qiao, A novel image encryption algorithm based on DNA encoding and spatiotemporal chaos,
      Entropy 17 (2015) 6954-6968. Implemented from Sections 2-4 of that paper; the key-tuple order and
      equation conventions follow Wen, Yu, Lu, Entropy 21 (2019) 246, Section 2.
ZGW13 Q. Zhang, L. Guo, X. Wei, A novel image fusion encryption algorithm based on DNA sequence operation and
      hyper-chaotic system, Optik 124 (2013) 3596-3600. Implemented from the description in Zhu & Zhu,
      Entropy 23 (2021) 804, Section 2 (the original paper was not accessible to us).

Choices the descriptions leave open are marked ASSUMPTION. None of them affects the attack, which uses only
the encryption oracle and never the internal values.
"""
import math
import numpy as np

# Table 1 of both papers. Letters are labelled A=0, T=1, G=2, C=3; CODE[r][letter] is the 2-bit code under rule r.
CODE = {1: (0, 3, 1, 2), 2: (0, 3, 2, 1), 3: (1, 2, 0, 3), 4: (1, 2, 3, 0),
        5: (2, 1, 0, 3), 6: (2, 1, 3, 0), 7: (3, 0, 1, 2), 8: (3, 0, 2, 1)}
A, T, G, C = 0, 1, 2, 3

def to_bases(img):
    """H x W bytes -> H x 4W two-bit values, most significant pair first (Song: 148 -> CGGA under rule 1)."""
    return np.stack([(img >> s) & 3 for s in (6, 4, 2, 0)], axis=-1).reshape(img.shape[0], -1).astype(np.uint8)

def from_bases(b):
    b = b.reshape(b.shape[0], -1, 4).astype(np.uint8)
    return (b[..., 0] << 6 | b[..., 1] << 4 | b[..., 2] << 2 | b[..., 3]).astype(np.uint8)

def encode(bits2, r):   # 2-bit values -> letters
    inv = np.empty(4, np.uint8); inv[list(CODE[r])] = np.arange(4); return inv[bits2]

def decode(letters, r):  # letters -> 2-bit values
    return np.asarray(CODE[r], np.uint8)[letters]

# ---------------------------------------------------------------- SQ15
SQ15_KEY = dict(x0=0.6434179, mu=3.7, K0=50, N0=100, alpha=1.57, beta=3.5, eps=0.3)  # Song, Section 4

def sq15_diffuse(img):
    """Keyless XOR diffusion (Wen Eq. 3): p'_1 = p_1 ^ p_HW, p'_{i+1} = p_i ^ p'_i, row-major (ASSUMPTION)."""
    p = img.ravel(); q = np.concatenate([[p[0] ^ p[-1]], p[:-1]]).astype(np.uint8)
    return np.bitwise_xor.accumulate(q).reshape(img.shape)

def sq15_undiffuse(img):
    d = img.ravel(); p = np.empty_like(d); p[:-1] = d[1:] ^ d[:-1]; p[-1] = p[0] ^ d[0]
    return p.reshape(img.shape)

def _logistic(x, mu, n):
    out = np.empty(n)
    for i in range(n): x = mu * x * (1 - x); out[i] = x
    return out

def _nca(x, a, b):
    c = (1 - b ** -4) / math.tan(a / (1 + b)) * (1 + 1 / b) ** b
    return c * np.tan(a * x) * (1 - x) ** b

def sq15_schedule(shape, k=SQ15_KEY):
    H, W = shape; L = 4 * W
    rE = int(8 * _logistic(k["x0"], k["mu"], k["K0"])[-1]) + 1          # Eq. 4; x_K0 = K0-th iterate
    u = _logistic(k["x0"], k["mu"], k["N0"] + L)[k["N0"]:]              # restart from x0, discard N0
    X = np.empty((H, L))
    for n in range(H):                                                  # NCA-CML, Eq. 2, periodic boundary
        f = _nca(u, k["alpha"], k["beta"]); u = (1 - k["eps"]) * f + k["eps"] / 2 * (np.roll(f, 1) + np.roll(f, -1))
        X[n] = u                                                        # ASSUMPTION: row n = state after n+1 updates
    return rE, np.argsort(X, axis=1, kind="stable"), np.argsort(X, axis=0, kind="stable")

def sq15_encrypt(img, k=SQ15_KEY):
    rE, RI, CI = sq15_schedule(img.shape, k)
    D1 = encode(to_bases(sq15_diffuse(img)), rE)
    D2 = np.take_along_axis(np.take_along_axis(D1, RI, axis=1), CI, axis=0)   # Eqs. 5, 6
    return from_bases(decode(D2, 9 - rE))                                       # Eq. 7

def sq15_decrypt(c, k=SQ15_KEY):
    rE, RI, CI = sq15_schedule(c.shape, k)
    D2 = encode(to_bases(c), 9 - rE)
    D1p = np.empty_like(D2); np.put_along_axis(D1p, CI, D2, axis=0)
    D1 = np.empty_like(D2); np.put_along_axis(D1, RI, D1p, axis=1)
    return sq15_undiffuse(from_bases(decode(D1, rE)))

# ---------------------------------------------------------------- ZGW13
ZGW13_KEY = dict(x0=0.3, y0=-0.4, z0=1.2, w0=1.0, a=36, b=3, c=28, d=16, g=0.2, h=0.001, key_image_seed=2013)  # Zhu & Zhu, Sec. 4
# DNA XOR of Table 2 (rows and columns in the order A, G, C, T), taken letter by letter.
_ORDER = (A, G, C, T)
_T2 = {A: (G, A, T, C), G: (A, G, C, T), C: (T, C, G, A), T: (C, T, A, G)}
DNAXOR = np.zeros((4, 4), np.uint8)
for _r, _row in _T2.items():
    for _c, _v in zip(_ORDER, _row): DNAXOR[_r, _c] = _v

def _chen(k, n):
    def f(s):
        x, y, z, w = s
        return np.array([k["a"] * (y - x), -x * z + k["d"] * x + k["c"] * y - w, x * y - k["b"] * z, x + k["g"]])
    s = np.array([k["x0"], k["y0"], k["z0"], k["w0"]], float); h = k["h"]; out = np.empty((n, 4))
    for i in range(n):                                                  # RK4; ASSUMPTION: no transient discarded
        k1 = f(s); k2 = f(s + h / 2 * k1); k3 = f(s + h / 2 * k2); k4 = f(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out[i] = s
    return out

def zgw13_schedule(shape, k=ZGW13_KEY):
    M, N = shape; tr = _chen(k, max(M, 4 * N))
    lx = np.argsort(tr[:M, 0], kind="stable"); ly = np.argsort(tr[:4 * N, 1], kind="stable")
    Kimg = np.random.default_rng(k["key_image_seed"]).integers(0, 256, shape, dtype=np.uint8)  # "randomly generated" key image
    return lx, ly, encode(to_bases(Kimg), 3)[lx][:, ly]

def zgw13_encrypt(img, k=ZGW13_KEY):
    lx, ly, Ks = zgw13_schedule(img.shape, k)
    Ps = encode(to_bases(img), 3)[lx][:, ly]                            # Steps 1, 3 (Eq. 2)
    return from_bases(decode(DNAXOR[Ps, Ks], 4))                        # Steps 4, 5

def zgw13_decrypt(c, k=ZGW13_KEY):
    lx, ly, Ks = zgw13_schedule(c.shape, k)
    inv = np.zeros((4, 4), np.uint8)                                    # solve DNAXOR[p, k] = v for p
    for p in range(4):
        for q in range(4): inv[DNAXOR[p, q], q] = p
    Ps = inv[encode(to_bases(c), 4), Ks]
    Pe = np.empty_like(Ps); Pe[np.ix_(lx, ly)] = Ps
    return from_bases(decode(Pe, 3))

# ---------------------------------------------------------------- generic attack
class BaseAttack:
    """Chosen-plaintext attack on any cipher of the form C = g(pi(B(P'))), where P' = pre(P) is public and
    invertible, B splits pixels into two-bit bases, pi is a secret permutation of base positions and g applies a
    secret, position-dependent bijection to each base. By Theorem 1 each bijection is affine, so three constant
    probes determine it; ceil(log4(4HW)) index images then reveal pi. Nothing about the rules, the chaotic
    system or the permutation structure is used."""
    def __init__(self, oracle, shape, pre_inv=None):
        H, W = shape; n = 4 * H * W; self.shape, self.pre_inv = shape, pre_inv
        q = lambda b: to_bases(oracle(pre_inv(from_bases(b)) if pre_inv else from_bases(b))).ravel()
        const = lambda v: np.full((H, 4 * W), v, np.uint8)
        g0, g1, g2 = q(const(0)), q(const(1)), q(const(2))
        self.table = np.stack([g0, g1, g2, g1 ^ g2 ^ g0])                 # g(3) = g(1)+g(2)+g(0): affine
        idx = np.arange(n); pos = np.zeros(n, np.int64); self.queries = 3
        for t in range(math.ceil(math.log(n, 4))):
            pos |= self._inv(q(((idx >> 2 * t) & 3).astype(np.uint8).reshape(H, 4 * W))).astype(np.int64) << 2 * t
            self.queries += 1
        self.pos = pos
    def _inv(self, y):
        x = np.zeros(y.size, np.uint8)
        for v in range(1, 4): x[self.table[v] == y] = v
        return x
    def decrypt(self, c):
        H, W = self.shape; out = np.empty(4 * H * W, np.uint8); out[self.pos] = self._inv(to_bases(c).ravel())
        p = from_bases(out.reshape(H, 4 * W))
        return self.pre_inv(p) if self.pre_inv else p
